package strategy

import (
	"math"
	"sort"
	"strings"
	"time"

	"github.com/npc1607/gp-context-lab/internal/algo"
	"github.com/npc1607/gp-context-lab/internal/dataset"
	"github.com/npc1607/gp-context-lab/internal/index"
	"github.com/npc1607/gp-context-lab/internal/ledger"
	"github.com/npc1607/gp-context-lab/internal/tokenizer"
)

type expVariant struct {
	name              string
	useGraph          bool
	useHeat           bool
	useBM25           bool
	useMMR            bool
	useKDPP           bool
	useLedger         bool
	useACTR           bool
	useEpochMask      bool
	cleanEpochWindow  bool // Fix mid-epoch double-break bug (single append-only commit per epoch)
	useSkiRentalGate  bool // Ski-Rental break-even + Lyapunov spatial pressure gate
	useMassClock      bool // Lebesgue token-mass clock instead of fixed turn stride
	useHeavyAdmission bool // Pre-cache heavy-hitter folding + query-salient oversized passage recall
	recallLast        bool // E4-B puts working set after epoch-frozen recent window
	useSurprisal      bool // E5 negative control
}

// ExperimentalStrategy implements E1..E5 and adaptive E4 variants via parameterized pipeline toggles.
type ExperimentalStrategy struct {
	cfg          Config
	variant      expVariant
	systemPrompt string
	tokenBudget  int

	embedder  index.Embedder
	entExt    index.EntityExtractor
	ledgerExt ledger.Extractor

	bm25       *index.BM25
	graph      *index.Graph
	actr       *algo.ACTRTracker
	ctxLedger  *ledger.ContextLedger
	turns      []storedTurn
	entityHist map[string][]int // entity -> turnIdxs mentioning it (for ACT-R reinforcement)

	// Cached ledger prefix to preserve byte stability when unchanged.
	lastLedgerVer  int
	lastLedgerText string

	// Cached working set across non-query continuation steps within an Epoch (E4).
	lastWSQuery  string
	lastWSEpoch  int
	lastWSChosen []algo.Candidate
	lastWSText   string
	lastWSToks   int

	// Adaptive Epoch state & audit counters.
	epochCommitStart   int
	epochCounter       int
	cumEvictRent       float64
	prevRecentStart    int
	prevFreezeBoundary int
	prevRecentToks     int
	prevWSToks         int
	prevBuiltTurns     int

	// Closed-loop API input_tokens calibration & frozen/hysteresis heavy-hitter map.
	calibrator  TokenCalibrator
	heavyFolded map[int]bool
}

func NewE1MMR(cfg Config) *ExperimentalStrategy {
	return newExp(cfg, expVariant{name: "E1-mmr", useMMR: true})
}
func NewE1KDPP(cfg Config) *ExperimentalStrategy {
	return newExp(cfg, expVariant{name: "E1-kdpp", useKDPP: true})
}
func NewE2PPR(cfg Config) *ExperimentalStrategy {
	return newExp(cfg, expVariant{name: "E2-ppr", useGraph: true, useBM25: true, useMMR: true})
}
func NewE2Heat(cfg Config) *ExperimentalStrategy {
	return newExp(cfg, expVariant{name: "E2-heat", useGraph: true, useHeat: true, useBM25: true, useMMR: true})
}
func NewE3(cfg Config) *ExperimentalStrategy {
	return newExp(cfg, expVariant{name: "E3", useGraph: true, useBM25: true, useMMR: true, useLedger: true, useACTR: true})
}
func NewE4A(cfg Config) *ExperimentalStrategy {
	return newExp(cfg, expVariant{name: "E4-A", useGraph: true, useBM25: true, useMMR: true, useLedger: true, useACTR: true, useEpochMask: true, recallLast: false})
}
func NewE4B(cfg Config) *ExperimentalStrategy {
	return newExp(cfg, expVariant{name: "E4-B", useGraph: true, useBM25: true, useMMR: true, useLedger: true, useACTR: true, useEpochMask: true, recallLast: true})
}
func NewE4Clean(cfg Config) *ExperimentalStrategy {
	return newExp(cfg, expVariant{name: "E4-Clean", useGraph: true, useBM25: true, useMMR: true, useLedger: true, useACTR: true, useEpochMask: true, cleanEpochWindow: true})
}
func NewE4Gate(cfg Config) *ExperimentalStrategy {
	return newExp(cfg, expVariant{name: "E4-Gate", useGraph: true, useBM25: true, useMMR: true, useLedger: true, useACTR: true, useEpochMask: true, cleanEpochWindow: true, useSkiRentalGate: true})
}
func NewE4Mass(cfg Config) *ExperimentalStrategy {
	return newExp(cfg, expVariant{name: "E4-Mass", useGraph: true, useBM25: true, useMMR: true, useLedger: true, useACTR: true, useEpochMask: true, cleanEpochWindow: true, useSkiRentalGate: true, useMassClock: true})
}
func NewE4Apex(cfg Config) *ExperimentalStrategy {
	return newExp(cfg, expVariant{name: "E4-Apex", useGraph: true, useBM25: true, useMMR: true, useLedger: true, useACTR: true, useEpochMask: true, cleanEpochWindow: true, useSkiRentalGate: true, useMassClock: true, useHeavyAdmission: true})
}
func NewE5Surprisal(cfg Config) *ExperimentalStrategy {
	return newExp(cfg, expVariant{name: "E5", useGraph: true, useBM25: true, useMMR: true, useSurprisal: true})
}

func newExp(cfg Config, v expVariant) *ExperimentalStrategy {
	return &ExperimentalStrategy{
		cfg:      cfg,
		variant:  v,
		embedder: index.NewHashNGramEmbedder(128),
	}
}

func (s *ExperimentalStrategy) Name() string { return s.variant.name }

func (s *ExperimentalStrategy) Reset(systemPrompt string, tokenBudget int) {
	s.systemPrompt = systemPrompt
	s.tokenBudget = tokenBudget
	if s.cfg.ExtractorMode == index.ModeOracle {
		s.entExt = index.OracleExtractor{}
		s.ledgerExt = ledger.OracleExtractor{}
	} else {
		s.entExt = index.HeuristicExtractor{}
		s.ledgerExt = ledger.NewHeuristicExtractor()
	}
	s.bm25 = index.NewBM25()
	s.graph = index.NewGraph()
	s.actr = algo.NewACTRTracker(s.cfg.ACTRDecay, -1.2, 1.0)
	s.ctxLedger = ledger.NewContextLedger()
	s.turns = nil
	s.entityHist = make(map[string][]int)
	s.lastLedgerVer = -1
	s.lastLedgerText = ""
	s.lastWSQuery = ""
	s.lastWSEpoch = -1
	s.lastWSChosen = nil
	s.lastWSText = ""
	s.lastWSToks = 0
	s.epochCommitStart = 0
	s.epochCounter = 0
	s.cumEvictRent = 0
	s.prevRecentStart = 0
	s.prevFreezeBoundary = 0
	s.prevRecentToks = 0
	s.prevWSToks = 0
	s.prevBuiltTurns = 0
	s.calibrator = TokenCalibrator{}
	s.heavyFolded = make(map[int]bool)
}

// ObserveAPIUsage updates closed-loop marginal token calibration from observed API input_tokens.
func (s *ExperimentalStrategy) ObserveAPIUsage(estTotalTokens, actualInputTokens int) {
	if !s.cfg.EnableCalibration {
		return
	}
	s.calibrator.RecordObservedInputTokens(estTotalTokens, actualInputTokens)
}

// Calibrator returns a snapshot of the closed-loop token calibration state.
func (s *ExperimentalStrategy) Calibrator() TokenCalibrator {
	return s.calibrator
}

func (s *ExperimentalStrategy) resolveTurnHeavy(turnIdx, heavyThresh int, heavyScale, rho float64) bool {
	st := s.turns[turnIdx]
	if st.turn.Role != "tool" {
		return false
	}
	mode := s.cfg.HeavyReevalMode
	if mode == "" {
		mode = HeavyModeFrozen
	}
	if mode == HeavyModeDynamic {
		return isHeavyObservationScaled(st.tokens, heavyThresh, heavyScale)
	}
	if prev, seen := s.heavyFolded[turnIdx]; seen {
		if prev {
			return true
		}
		if mode == HeavyModeHysteresis {
			// Hysteresis band (+25%) or critical spatial pressure (>= 0.88) allows safe retroactive folding.
			hystThresh := int(float64(heavyThresh) * 1.25)
			if isHeavyObservationScaled(st.tokens, hystThresh, heavyScale) || (rho >= 0.88 && isHeavyObservationScaled(st.tokens, heavyThresh, heavyScale)) {
				s.heavyFolded[turnIdx] = true
				return true
			}
		}
		return false
	}
	val := isHeavyObservationScaled(st.tokens, heavyThresh, heavyScale)
	s.heavyFolded[turnIdx] = val
	return val
}

func (s *ExperimentalStrategy) OnTurn(turn dataset.Turn) error {
	turnIdx := len(s.turns)
	txt := turn.RenderText()
	tokIDs := tokenizer.Encode(txt)
	vec := s.embedder.Embed(txt)
	ents := s.entExt.ExtractTurn(turn)

	entSet := make(map[string]struct{}, len(ents))
	for _, e := range ents {
		entSet[e] = struct{}{}
	}

	st := storedTurn{
		turn:     turn,
		text:     txt,
		tokens:   len(tokIDs),
		tokIDs:   tokIDs,
		vec:      vec,
		entities: ents,
		entSet:   entSet,
		density:  algo.ZlibDensityPenalty(txt),
		entropy:  algo.UnigramSurprisal(txt),
	}
	s.turns = append(s.turns, st)

	if s.variant.useBM25 {
		s.bm25.AddDoc(txt)
	}
	if s.variant.useGraph {
		s.graph.AddTurn(turnIdx, turn, ents, vec)
	}
	if s.variant.useACTR {
		s.actr.EnsureTurn(turnIdx, turn.TurnID)
		for _, e := range ents {
			for _, prevIdx := range s.entityHist[e] {
				s.actr.RecordAccess(prevIdx, turn.TurnID)
			}
			s.entityHist[e] = append(s.entityHist[e], turnIdx)
		}
	}
	if s.variant.useLedger {
		s.ledgerExt.ProcessTurn(turn, s.ctxLedger)
	}
	return nil
}

func (s *ExperimentalStrategy) BuildPrompt(query string, atTurn int) (PromptAssembly, BuildMetrics, error) {
	start := time.Now()
	n := len(s.turns)

	// 1. Determine recent verbatim window & epoch-frozen masking boundary.
	recentStart := n - s.cfg.RecentWindow
	if recentStart < 0 {
		recentStart = 0
	}
	freezeBoundary := recentStart
	var recentBuf strings.Builder
	recentTokens := 0
	var recentIDs []string
	inRecentVerbatim := make([]bool, n)

	heavyThresh := resolveHeavyThreshold(s.cfg.HeavyTokens)
	heavyDigest := s.cfg.HeavyDigestTokens
	if heavyDigest <= 0 {
		heavyDigest = 420
	}

	if s.variant.cleanEpochWindow && s.variant.useEpochMask {
		// Clean append-only Epoch windowing (eliminates mid-epoch double-break bug).
		candNewStart := n - s.cfg.RecentWindow
		if candNewStart < 0 {
			candNewStart = 0
		}

		// Estimate spatial pressure and evaluate post-consumption heavy-hitter folding status.
		heavyScale := 1.0
		if s.cfg.EnableCalibration {
			heavyScale = s.calibrator.EffectiveScale()
		}
		rawRecentSum := 0
		for i := s.epochCommitStart; i < n; i++ {
			rawRecentSum += s.turns[i].tokens
		}
		pressureRecent := rawRecentSum
		if s.cfg.EnableCalibration && (s.calibrator.LastObservedInputTokens > 0 || heavyScale > 1.0) {
			sysBase := tokenizer.Count(s.systemPrompt) + s.cfg.BaseToolsTokens
			calFull := s.calibrator.CalibrateContextTokens(sysBase + s.prevWSToks + rawRecentSum)
			if calAdj := calFull - sysBase - s.prevWSToks; calAdj > pressureRecent {
				pressureRecent = calAdj
			}
		}
		softRatio := s.cfg.SoftWindowRatio
		if softRatio <= 0 {
			softRatio = 2.0
		}
		wSoft := math.Max(float64(s.tokenBudget), softRatio*float64(s.tokenBudget))
		rho := float64(pressureRecent) / math.Max(1.0, wSoft)

		isHeavyTurn := make(map[int]bool)
		curRecentToks := 0
		deltaEvict := 0
		for i := s.epochCommitStart; i < n; i++ {
			st := s.turns[i]
			tk := st.tokens
			if s.variant.useHeavyAdmission && st.turn.Role == "tool" && i < n-2 {
				if s.resolveTurnHeavy(i, heavyThresh, heavyScale, rho) {
					isHeavyTurn[i] = true
					tk = heavyDigest
				}
			}
			curRecentToks += tk
			if i < candNewStart {
				deltaEvict += tk
			}
		}
		pressureToks := curRecentToks
		if s.cfg.EnableCalibration && (s.calibrator.LastObservedInputTokens > 0 || heavyScale > 1.0) {
			sysBase := tokenizer.Count(s.systemPrompt) + s.cfg.BaseToolsTokens
			calFull := s.calibrator.CalibrateContextTokens(sysBase + s.prevWSToks + curRecentToks)
			if calAdj := calFull - sysBase - s.prevWSToks; calAdj > pressureToks {
				pressureToks = calAdj
			}
		}

		if candNewStart > s.epochCommitStart {
			doCommit := false
			if s.variant.useMassClock {
				// Lebesgue Token-Mass Clock + 2-competitive Ski-Rental cumulative rent.
				s.cumEvictRent += 0.10 * float64(deltaEvict)
				if n-s.epochCommitStart >= s.cfg.RecentWindow+2 {
					lInv := s.prevWSToks + s.prevRecentToks
					doCommit, _ = shouldCommitEpoch(deltaEvict, lInv, pressureToks, s.tokenBudget, s.epochCommitStart, s.cumEvictRent, true, s.cfg)
				}
			} else if s.variant.useSkiRentalGate {
				// Fixed-stride checkpoint gated by Ski-Rental break-even & Lyapunov drift.
				epochStep := s.cfg.Epoch
				if epochStep <= 1 {
					epochStep = 8
				}
				if n-s.epochCommitStart >= epochStep {
					lInv := s.prevWSToks + s.prevRecentToks
					doCommit, _ = shouldCommitEpoch(deltaEvict, lInv, pressureToks, s.tokenBudget, s.epochCommitStart, 0, false, s.cfg)
				}
			} else {
				// E4-Clean: fixed stride, clean single-break window.
				epochStep := s.cfg.Epoch
				if epochStep <= 1 {
					epochStep = 8
				}
				if n-s.epochCommitStart >= epochStep {
					doCommit = true
				}
			}

			if doCommit {
				s.epochCommitStart = candNewStart
				s.epochCounter++
				s.cumEvictRent = 0
			}
		}
		recentStart = s.epochCommitStart
		freezeBoundary = s.epochCommitStart

		for i := recentStart; i < n; i++ {
			st := s.turns[i]
			override := ""
			if isHeavyTurn[i] {
				override = condenseStructural(st.turn, heavyDigest)
			}
			line := formatTurn(st.turn, override)
			recentBuf.WriteString(line)
			recentTokens += tokenizer.Count(line)
			if override == "" {
				inRecentVerbatim[i] = true
				recentIDs = append(recentIDs, st.turn.EntryID)
			}
		}
	} else if s.variant.useEpochMask && s.cfg.Epoch > 1 {
		// In Epoch-frozen mode, keep an append-only block from the latest epoch checkpoint
		// (frozen older tool outputs in prior epochs stay masked; current epoch stays verbatim).
		epochStep := s.cfg.Epoch
		epochStart := ((n - 1) / epochStep) * epochStep
		if epochStart < 0 {
			epochStart = 0
		}
		if n-epochStart < s.cfg.RecentWindow && epochStart >= epochStep {
			epochStart -= epochStep
		}
		recentStart = epochStart
		freezeBoundary = ((n - 1) / epochStep) * epochStep
		for i := recentStart; i < n; i++ {
			st := s.turns[i]
			override := ""
			if i < freezeBoundary && shouldMaskObservation(st.turn) {
				override = maskedPlaceholder(st.turn)
			}
			line := formatTurn(st.turn, override)
			recentBuf.WriteString(line)
			recentTokens += tokenizer.Count(line)
			if override == "" {
				inRecentVerbatim[i] = true
				recentIDs = append(recentIDs, st.turn.EntryID)
			}
		}
	} else {
		for i := recentStart; i < n; i++ {
			line := formatTurn(s.turns[i].turn, "")
			recentBuf.WriteString(line)
			recentTokens += s.turns[i].tokens
			inRecentVerbatim[i] = true
			recentIDs = append(recentIDs, s.turns[i].turn.EntryID)
		}
	}

	// 2. Render canonical L1 ContextLedger (only active constraints + minimal supersedes footnotes).
	ledgerText := ""
	ledgerToks := 0
	var activeLedgerIDs []string
	var supersededSet map[string]struct{}
	if s.variant.useLedger {
		if s.ctxLedger.Version != s.lastLedgerVer {
			s.lastLedgerText = s.ctxLedger.CanonicalRender()
			s.lastLedgerVer = s.ctxLedger.Version
		}
		ledgerText = s.lastLedgerText
		ledgerToks = tokenizer.Count(ledgerText)
		activeLedgerIDs = s.ctxLedger.ActiveProvenanceEntryIDs()
		supersededSet = s.ctxLedger.SupersededEntryIDs()
	}

	curEpoch := 0
	if s.variant.cleanEpochWindow {
		curEpoch = s.epochCounter
	} else if s.cfg.Epoch > 0 && n > 0 {
		curEpoch = (n - 1) / s.cfg.Epoch
	}
	var chosen []algo.Candidate
	var wsText string
	var wsToks int
	if s.variant.useEpochMask && query == "continue" && s.lastWSEpoch == curEpoch && s.lastWSChosen != nil {
		chosen = s.lastWSChosen
		wsText = s.lastWSText
		wsToks = s.lastWSToks
	} else {
		// 3. Score historical candidate turns not verbatim in SegRecentWindow.
		qVec := s.embedder.Embed(query)
		denseScores := make([]float64, n)
		for i := 0; i < n; i++ {
			denseScores[i] = math.Max(0, index.Cosine(qVec, s.turns[i].vec))
		}

		var bm25Norm []float64
		if s.variant.useBM25 {
			bm25Norm = algo.NormalizeMinMax(s.bm25.Score(query))
		}

		var qEnts []string
		var graphNorm []float64
		hasQueryEntities := false
		if s.variant.useGraph {
			qEnts = s.entExt.ExtractQuery(query)
			hasQueryEntities = s.graph.CountMatchedEntities(qEnts) > 0
			seedStart := n - s.cfg.RecentWindow
			if seedStart < 0 {
				seedStart = 0
			}
			recentIdxs := make([]int, 0, n-seedStart)
			for i := n - 1; i >= seedStart; i-- {
				recentIdxs = append(recentIdxs, i)
			}
			seed := s.graph.BuildSeedDistribution(qEnts, recentIdxs)
			var diffused []float64
			if s.variant.useHeat {
				diffused = algo.HeatKernel(s.graph, seed, s.cfg.HeatT, 8, s.cfg.DegreeBeta)
			} else {
				diffused = algo.PersonalizedPageRank(s.graph, seed, s.cfg.Alpha, 20, s.cfg.DegreeBeta)
			}
			graphNorm = algo.NormalizeMinMax(s.graph.ProjectMessageScores(diffused, 120.0))
		}

		var rrfScores []float64
		if s.variant.useGraph || s.variant.useBM25 {
			signals := [][]float64{algo.NormalizeMinMax(denseScores)}
			weights := []float64{0.25}
			if s.variant.useBM25 {
				signals = append(signals, bm25Norm)
				if !s.variant.useGraph || hasQueryEntities {
					weights = append(weights, 0.35)
				} else {
					weights = append(weights, 0.60)
				}
			}
			if s.variant.useGraph {
				signals = append(signals, graphNorm)
				if hasQueryEntities {
					weights = append(weights, 0.55)
				} else {
					// Without explicit query entities, keep recent-seeded PPR as a mild tiebreaker.
					weights = append(weights, 0.15)
				}
			}
			rrfScores = algo.WeightedRRF(signals, weights, 15.0)
		}

		// Compute max entropy for E5 negative control normalization.
		maxEntropy := 1.0
		if s.variant.useSurprisal {
			maxEntropy = 1e-6
			for i := 0; i < n; i++ {
				if inRecentVerbatim[i] {
					continue
				}
				if s.turns[i].entropy > maxEntropy {
					maxEntropy = s.turns[i].entropy
				}
			}
		}

		cands := make([]algo.Candidate, 0, n)
		for i := 0; i < n; i++ {
			if inRecentVerbatim[i] {
				continue
			}
			st := s.turns[i]
			// E3/E4 suppresses entries belonging to superseded constraints from working-set recall.
			if s.variant.useLedger {
				if _, isSup := supersededSet[st.turn.EntryID]; isSup {
					continue
				}
			}

			var w float64
			if s.variant.useSurprisal {
				// Negative control E5: raw surprisal dominates candidate ranking (demonstrating high-entropy noise takeover).
				w = st.entropy / maxEntropy
			} else if s.variant.useGraph || s.variant.useBM25 {
				var baseRel float64
				if hasQueryEntities {
					baseRel = 0.20*denseScores[i] + 0.35*bm25Norm[i] + 0.45*graphNorm[i]
				} else if s.variant.useGraph && s.variant.useBM25 {
					baseRel = 0.25*denseScores[i] + 0.65*bm25Norm[i] + 0.10*graphNorm[i]
				} else if s.variant.useBM25 {
					baseRel = 0.35*denseScores[i] + 0.65*bm25Norm[i]
				} else {
					baseRel = 0.55*denseScores[i] + 0.45*graphNorm[i]
				}
				if len(rrfScores) == n {
					baseRel = 0.55*baseRel + 0.45*rrfScores[i]
				}
				timeW := 1.0
				if s.variant.useACTR {
					timeW = s.actr.TimeWeight(i, atTurn)
				}
				w = (0.3 + 0.7*timeW) * st.density * baseRel
			} else {
				// E1 (MMR / k-DPP over pure dense similarity).
				w = denseScores[i]
			}

			cands = append(cands, algo.Candidate{
				TurnIdx:  i,
				EntryID:  st.turn.EntryID,
				Weight:   w,
				Tokens:   st.tokens,
				Vec:      st.vec,
				Entities: st.entSet,
			})
		}

		// Two-stage candidate truncation to N <= 200 and min-max normalize weights into [0, 1]
		// so MMR relevance vs redundancy trade-off is scale-invariant.
		sort.Slice(cands, func(i, j int) bool {
			return cands[i].Weight > cands[j].Weight
		})
		if len(cands) > 200 {
			cands = cands[:200]
		}
		if len(cands) > 0 && cands[0].Weight > 0 {
			maxW := cands[0].Weight
			for i := range cands {
				cands[i].Weight /= maxW
			}
		}

		// 4. Select diverse subset within recall budget (E4 reuses working set during continuation steps inside the same Epoch).
		// Guarantee a smooth WorkingSet budget floor so wide EpochRecentWindows do not starve multi-hop recall.
		floorRatio := s.cfg.WorkingSetFloorRatio
		if floorRatio <= 0 || floorRatio > 1.0 {
			floorRatio = 0.65
		}
		minRecallBudget := int(float64(s.tokenBudget) * floorRatio)
		recallBudget := s.tokenBudget - ledgerToks - recentTokens
		if recallBudget < minRecallBudget {
			recallBudget = minRecallBudget
		}

		// In heavy-admission mode, condense top truly-oversized WorkingSet candidates (> 50% recallBudget)
		// into query-salient verbatim passages on real queries so multi-thousand-token dumps neither blow
		// recallBudget nor bloat continuation turns.
		var candOverrides map[int]string
		if s.variant.useHeavyAdmission && query != "continue" && len(cands) > 0 {
			candOverrides = make(map[int]string)
			oversizeCutoff := recallBudget / 2
			if oversizeCutoff < heavyDigest+200 {
				oversizeCutoff = heavyDigest + 200
			}
			limit := len(cands)
			if limit > 20 {
				limit = 20
			}
			for ci := 0; ci < limit; ci++ {
				if cands[ci].Tokens > oversizeCutoff {
					passage, pToks := extractQuerySalientPassage(s.turns[cands[ci].TurnIdx].turn, query, qEnts, heavyDigest)
					if pToks > 0 && pToks < cands[ci].Tokens {
						candOverrides[cands[ci].TurnIdx] = passage
						cands[ci].Tokens = pToks
					}
				}
			}
		}

		switch {
		case s.variant.useKDPP:
			chosen = algo.SelectBudgetedKDPP(cands, recallBudget, s.cfg.Eta)
		case s.variant.useMMR:
			chosen = algo.SelectBudgetedMMR(cands, recallBudget, s.cfg.Lambda, s.cfg.Eta)
		default:
			used := 0
			for _, c := range cands {
				if c.Tokens > 0 && used+c.Tokens <= recallBudget {
					chosen = append(chosen, c)
					used += c.Tokens
				}
			}
		}

		// Sort chosen working-set entries in chronological turn order for coherent reading.
		sort.Slice(chosen, func(i, j int) bool {
			return chosen[i].TurnIdx < chosen[j].TurnIdx
		})
		for _, c := range chosen {
			wsToks += c.Tokens
		}
		wsText = formatWorkingSetWithOverrides(chosen, s.turns, candOverrides)
		if s.variant.useEpochMask {
			s.lastWSQuery = query
			s.lastWSEpoch = curEpoch
			s.lastWSChosen = chosen
			s.lastWSText = wsText
			s.lastWSToks = wsToks
		}
	}

	wsIDs := make([]string, 0, len(chosen))
	for _, c := range chosen {
		wsIDs = append(wsIDs, c.EntryID)
	}

	// 5. Assemble segments (respecting E4-A vs E4-B cache layout ordering).
	segs := []PromptSegment{makeSystemSegment(s.systemPrompt, s.cfg.BaseToolsTokens)}
	if ledgerText != "" {
		segs = append(segs, makeSegment(SegLedger, ledgerText))
	}
	if s.variant.recallLast {
		// E4-B: stable prefix through recent window, dynamic working set placed right before query.
		segs = append(segs,
			makeSegment(SegRecentWindow, recentBuf.String()),
			makeSegment(SegWorkingSet, wsText),
			makeSegment(SegQuery, query),
		)
	} else {
		segs = append(segs,
			makeSegment(SegWorkingSet, wsText),
			makeSegment(SegRecentWindow, recentBuf.String()),
			makeSegment(SegQuery, query),
		)
	}

	// SelectedEntryIDs includes active ledger provenance; PollutedEntryIDs excludes ledger footnotes.
	pollutedIDs := uniqueAppend(nil, wsIDs...)
	pollutedIDs = uniqueAppend(pollutedIDs, recentIDs...)
	selectedIDs := uniqueAppend(nil, activeLedgerIDs...)
	selectedIDs = uniqueAppend(selectedIDs, pollutedIDs...)

	// Audit Epoch switch ROI against previous BuildPrompt state.
	epochSwitched := false
	epochSaved := 0
	epochInvalidated := 0
	if s.variant.useEpochMask && s.prevBuiltTurns > 0 && (recentStart != s.prevRecentStart || freezeBoundary != s.prevFreezeBoundary) {
		epochSwitched = true
		addedToks := 0
		for i := s.prevBuiltTurns; i < n; i++ {
			addedToks += s.turns[i].tokens
		}
		epochInvalidated = s.prevWSToks + s.prevRecentToks
		epochSaved = (s.prevRecentToks + addedToks - recentTokens) - (wsToks - s.prevWSToks)
	}
	s.prevRecentStart = recentStart
	s.prevFreezeBoundary = freezeBoundary
	s.prevRecentToks = recentTokens
	s.prevWSToks = wsToks
	s.prevBuiltTurns = n

	asm := PromptAssembly{
		Segments:               segs,
		SelectedEntryIDs:       selectedIDs,
		PollutedEntryIDs:       pollutedIDs,
		WorkingSetTokens:       wsToks,
		WorkingSetCands:        chosen,
		EpochSwitched:          epochSwitched,
		EpochSavedTokens:       epochSaved,
		EpochInvalidatedTokens: epochInvalidated,
	}
	return asm, BuildMetrics{TotalMs: float64(time.Since(start).Microseconds()) / 1000.0}, nil
}
