package strategy

import (
	"fmt"
	"math"
	"sort"
	"strings"

	"github.com/npc1607/gp-context-lab/internal/dataset"
	"github.com/npc1607/gp-context-lab/internal/index"
	"github.com/npc1607/gp-context-lab/internal/tokenizer"
)

// TokenCalibrator implements closed-loop marginal EMA calibration against observed API input_tokens,
// matching gp/internal/agent/compact.go (RecordObservedInputTokens) & observation.go (CalibrateContextTokens).
type TokenCalibrator struct {
	LastObservedEstTokens   int
	LastObservedInputTokens int
	TokenScale              float64
}

// EffectiveScale returns the bounded marginal tokenizer scale in [1.0, 2.0].
func (tc TokenCalibrator) EffectiveScale() float64 {
	if tc.TokenScale > 1.0 && !math.IsNaN(tc.TokenScale) && !math.IsInf(tc.TokenScale, 0) {
		return math.Min(2.0, tc.TokenScale)
	}
	return 1.0
}

// RecordObservedInputTokens updates the marginal EMA scale when total estimated tokens grow cleanly.
func (tc *TokenCalibrator) RecordObservedInputTokens(estTotalTokens, actualInputTokens int) {
	if estTotalTokens <= 0 || actualInputTokens <= 0 {
		return
	}
	prevEst := tc.LastObservedEstTokens
	prevIn := tc.LastObservedInputTokens
	scale := tc.EffectiveScale()
	if prevEst > 0 && prevIn > 0 && estTotalTokens > prevEst+200 && actualInputTokens > prevIn {
		marginal := float64(actualInputTokens-prevIn) / float64(estTotalTokens-prevEst)
		if marginal < 1.0 {
			marginal = 1.0
		} else if marginal > 2.0 {
			marginal = 2.0
		}
		if scale <= 1.0 {
			scale = marginal
		} else {
			scale = 0.6*scale + 0.4*marginal
		}
	}
	tc.LastObservedEstTokens = estTotalTokens
	tc.LastObservedInputTokens = actualInputTokens
	tc.TokenScale = scale
}

// CalibrateContextTokens aligns local token estimation against observed API input_tokens
// using upstream overhead anchoring plus marginal scaling.
func (tc TokenCalibrator) CalibrateContextTokens(estTokens int) int {
	if estTokens <= 0 {
		if tc.LastObservedInputTokens > 0 {
			return tc.LastObservedInputTokens
		}
		return 0
	}
	scale := tc.EffectiveScale()
	if tc.LastObservedInputTokens <= 0 || tc.LastObservedEstTokens <= 0 {
		if scale > 1.0 {
			return int(math.Round(float64(estTokens) * scale))
		}
		return estTokens
	}
	delta := estTokens - tc.LastObservedEstTokens
	projected := tc.LastObservedInputTokens + int(math.Round(float64(delta)*scale))
	if projected > estTokens {
		return projected
	}
	return estTokens
}

// SimulateAPIInputTokens models upstream system/tool bias plus marginal BPE tokenizer divergence.
func SimulateAPIInputTokens(localTokens, biasTokens int, marginalScale float64) int {
	if marginalScale <= 0 {
		marginalScale = 1.0
	}
	if biasTokens < 0 {
		biasTokens = 0
	}
	return biasTokens + int(math.Round(float64(localTokens)*marginalScale))
}

func resolveHeavyThreshold(heavyTokens int) int {
	if heavyTokens <= 0 {
		return 2400
	}
	if heavyTokens < 1200 {
		return 1200
	}
	return heavyTokens
}

func isHeavyObservationScaled(tokens int, heavyTokens int, scale float64) bool {
	est := float64(tokens)
	if scale > 1.0 {
		est *= math.Min(1.8, scale)
	}
	return est > float64(heavyTokens)
}

// shouldCommitEpoch evaluates whether advancing the Epoch commit boundary is economically
// justified under Anthropic prefix-caching amortization, 2-competitive Ski-Rental stopping,
// and nonlinear Lyapunov spatial pressure.
//
// Break-even horizon:
//   K* = ((c_w - c_r) * L_inv - c_w * deltaNet) / (c_r * deltaNet)
// Rebuild penalty:
//   C_rebuild = max(0, (c_w - c_r) * L_inv - c_w * deltaNet)
// In mass-clock mode (useCumRent=true), triggers when cumulative holding rent >= C_rebuild / P(rho),
// yielding a provably 2-competitive online stopping rule.
func shouldCommitEpoch(
	deltaEvict int,
	lInv int,
	pressureToks int,
	tokenBudget int,
	epochCommitStart int,
	cumRent float64,
	useCumRent bool,
	cfg Config,
) (commit bool, netSaved int) {
	if deltaEvict <= 0 {
		return false, 0
	}
	floorRatio := cfg.WorkingSetFloorRatio
	if floorRatio <= 0 || floorRatio > 1.0 {
		floorRatio = 0.65
	}
	wsBudget := int(float64(tokenBudget) * floorRatio)

	// On the very first eviction from commitStart==0, evicted turns enter WorkingSet eligibility.
	// Subtract expected WorkingSet fill so we never break cache for zero net token reduction.
	wsGrowth := 0
	if epochCommitStart == 0 {
		wsGrowth = deltaEvict
		if wsBudget < wsGrowth {
			wsGrowth = wsBudget
		}
	}
	netSaved = deltaEvict - wsGrowth
	if netSaved <= 0 {
		return false, netSaved
	}

	softRatio := cfg.SoftWindowRatio
	if softRatio <= 0 {
		softRatio = 2.0
	}
	wSoft := math.Max(float64(tokenBudget), softRatio*float64(tokenBudget))
	if wSoft <= 0 {
		wSoft = 6000.0
	}
	rho := float64(pressureToks) / wSoft
	gamma := cfg.PressureGamma
	if gamma <= 0 {
		gamma = 3.0
	}
	h0 := cfg.BreakEvenHorizon
	if h0 <= 0 {
		h0 = 16.0
	}
	// Lyapunov drift pressure stays idle (1.0) below 0.70*W_soft, then grows quadratically as rho -> 1.0.
	pressureBoost := 1.0
	if rho > 0.70 {
		excess := math.Min(1.0, (rho-0.70)/0.30)
		pressureBoost = 1.0 + gamma*(excess*excess)/(1.0-0.75*excess*excess)
	}

	minSavings := cfg.MinEpochSavings
	if minSavings <= 0 {
		minSavings = 2048
	}
	if rho > 0.80 {
		relief := math.Max(0.25, 1.0-0.75*(rho-0.80)/0.40)
		minSavings = int(float64(minSavings) * relief)
	}
	if capMin := tokenBudget / 2; capMin > 0 && minSavings > capMin {
		minSavings = capMin
	}
	if netSaved < minSavings {
		return false, netSaved
	}

	// Hard negative-ROI guard: never allow netSaved < 0.12 * L_inv unless spatial pressure is critical (rho >= 0.95).
	if lInv > 0 && float64(netSaved) < 0.12*float64(lInv) && rho < 0.95 {
		return false, netSaved
	}

	rebuildCost := math.Max(0.0, 1.15*float64(lInv)-1.25*float64(netSaved))
	if useCumRent {
		// 2-competitive Ski-Rental stopping rule: switch when cumulative holding waste >= C_rebuild / P(rho).
		return cumRent >= rebuildCost/pressureBoost, netSaved
	}

	// Break-even horizon check for fixed-stride checkpoints.
	kStar := rebuildCost / (0.10 * float64(netSaved))
	hEff := h0 * pressureBoost
	return kStar <= hEff, netSaved
}

// condenseStructural performs structure-preserving head + anchor + tail folding for
// heavy-hitter tool outputs before they inflate the cached prefix.
func condenseStructural(t dataset.Turn, maxTokens int) string {
	if maxTokens <= 0 {
		maxTokens = 600
	}
	raw := t.RenderText()
	lines := strings.Split(raw, "\n")
	if len(lines) <= 12 {
		return raw
	}

	type linePick struct {
		idx int
		txt string
	}
	picked := make(map[int]bool)
	usedToks := 0
	var picks []linePick

	addLine := func(idx int) bool {
		if idx < 0 || idx >= len(lines) || picked[idx] {
			return true
		}
		ln := lines[idx]
		if len(ln) > 360 {
			ln = ln[:360] + "..."
		}
		tk := tokenizer.Count(ln) + 1
		if usedToks+tk > maxTokens && len(picks) > 0 {
			return false
		}
		picked[idx] = true
		picks = append(picks, linePick{idx: idx, txt: ln})
		usedToks += tk
		return true
	}

	// 1. Head lines (~35% budget) for file paths, schemas, and frontmatter.
	headCap := maxTokens * 35 / 100
	for i := 0; i < len(lines) && usedToks < headCap; i++ {
		if !addLine(i) {
			break
		}
	}
	// 2. Tail lines (~25% budget) for summaries, totals, and final assertions.
	tailCap := usedToks + maxTokens*25/100
	for i := len(lines) - 1; i >= 0 && usedToks < tailCap; i-- {
		if !addLine(i) {
			break
		}
	}
	// 3. Structural anchor lines (headings, func/type signatures, SQL/errors, diff headers) in middle.
	for i := 0; i < len(lines) && usedToks < maxTokens; i++ {
		if picked[i] {
			continue
		}
		tr := strings.TrimSpace(lines[i])
		if isStructuralAnchorLine(tr) {
			if !addLine(i) {
				break
			}
		}
	}

	sort.Slice(picks, func(i, j int) bool { return picks[i].idx < picks[j].idx })

	var b strings.Builder
	prev := -1
	for _, p := range picks {
		if prev >= 0 && p.idx > prev+1 {
			b.WriteString(fmt.Sprintf("... [%d lines omitted; call_id=%s] ...\n", p.idx-prev-1, t.ToolCallID))
		}
		b.WriteString(p.txt)
		b.WriteByte('\n')
		prev = p.idx
	}
	if prev >= 0 && prev < len(lines)-1 {
		b.WriteString(fmt.Sprintf("... [%d trailing lines omitted; call_id=%s] ...", len(lines)-1-prev, t.ToolCallID))
	}
	return strings.TrimSpace(b.String())
}

func isStructuralAnchorLine(tr string) bool {
	if tr == "" {
		return false
	}
	prefixes := []string{"#", "##", "###", "func ", "type ", "class ", "def ", "diff --git", "SELECT ", "FROM ", "title:", "> [!", "ERROR", "FAIL", "panic:"}
	for _, p := range prefixes {
		if strings.HasPrefix(tr, p) {
			return true
		}
	}
	return strings.Contains(tr, ".go:") || strings.Contains(tr, ".proto") || strings.Contains(tr, "TODO")
}

// extractQuerySalientPassage extracts verbatim high-signal lines (+1/-1 context) from an oversized
// historical turn so it can participate in WorkingSet recall within budget without full-blob eviction.
func extractQuerySalientPassage(t dataset.Turn, query string, qEnts []string, maxTokens int) (string, int) {
	if maxTokens <= 0 {
		maxTokens = 600
	}
	raw := t.RenderText()
	lines := strings.Split(raw, "\n")
	if len(lines) <= 8 {
		txt := formatTurn(t, "")
		return txt, tokenizer.Count(txt)
	}

	qToks := index.CodeTokenize(query)
	qTermSet := make(map[string]struct{}, len(qToks)+len(qEnts))
	for _, qt := range qToks {
		if len(qt) >= 2 {
			qTermSet[qt] = struct{}{}
		}
	}
	for _, qe := range qEnts {
		qTermSet[strings.ToLower(qe)] = struct{}{}
	}

	type lineScore struct {
		idx   int
		score float64
	}
	scores := make([]lineScore, len(lines))
	for i, ln := range lines {
		s := 0.0
		tr := strings.TrimSpace(ln)
		if tr == "" {
			scores[i] = lineScore{idx: i, score: 0}
			continue
		}
		if i < 4 {
			s += 1.5
		}
		if isStructuralAnchorLine(tr) {
			s += 1.2
		}
		low := strings.ToLower(tr)
		for qt := range qTermSet {
			if strings.Contains(low, qt) {
				if len(qt) >= 6 {
					s += 3.0
				} else {
					s += 1.5
				}
			}
		}
		for _, tok := range index.CodeTokenize(tr) {
			if _, ok := qTermSet[tok]; ok {
				s += 2.0
			}
		}
		scores[i] = lineScore{idx: i, score: s}
	}

	sort.Slice(scores, func(i, j int) bool {
		if scores[i].score == scores[j].score {
			return scores[i].idx < scores[j].idx
		}
		return scores[i].score > scores[j].score
	})

	picked := make([]bool, len(lines))
	budget := maxTokens - 24 // reserve header/ellipsis overhead
	if budget < 120 {
		budget = maxTokens
	}
	used := 0

	tryPick := func(idx int) bool {
		if idx < 0 || idx >= len(lines) || picked[idx] {
			return true
		}
		ln := lines[idx]
		if len(ln) > 400 {
			ln = ln[:400] + "..."
		}
		tk := tokenizer.Count(ln) + 1
		if used+tk > budget && used > 0 {
			return false
		}
		picked[idx] = true
		used += tk
		return true
	}

	// Always include first 2 header lines for provenance context.
	_ = tryPick(0)
	_ = tryPick(1)

	for _, ls := range scores {
		if ls.score <= 0 && used >= budget/2 {
			break
		}
		if !tryPick(ls.idx) {
			break
		}
		if ls.score > 1.0 {
			_ = tryPick(ls.idx - 1)
			_ = tryPick(ls.idx + 1)
		}
	}

	var body strings.Builder
	prev := -1
	for i, ln := range lines {
		if !picked[i] {
			continue
		}
		if prev >= 0 && i > prev+1 {
			body.WriteString("...\n")
		}
		if len(ln) > 400 {
			ln = ln[:400] + "..."
		}
		body.WriteString(ln)
		body.WriteByte('\n')
		prev = i
	}
	formatted := formatTurn(t, strings.TrimSpace(body.String()))
	return formatted, tokenizer.Count(formatted)
}
