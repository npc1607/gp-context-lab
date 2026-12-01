package strategy_test

import (
	"strings"
	"testing"

	"github.com/npc1607/gp-context-lab/internal/cache"
	"github.com/npc1607/gp-context-lab/internal/dataset"
	"github.com/npc1607/gp-context-lab/internal/index"
	"github.com/npc1607/gp-context-lab/internal/strategy"
	"github.com/npc1607/gp-context-lab/internal/tokenizer"
)

func TestE4AGoldenPromptPrefixStabilityWithinEpoch(t *testing.T) {
	cfg := strategy.DefaultConfig()
	cfg.Epoch = 8
	cfg.RecentWindow = 4
	cfg.BaseToolsTokens = 1024
	cfg.ExtractorMode = index.ModeOracle

	s := strategy.NewE4A(cfg)
	s.Reset("You are gp.", 1200)

	sim := cache.NewSimulator(1024)

	// Add initial turns and verify append-only prefix stability across continuation turns inside Epoch 0.
	turns := []dataset.Turn{
		{TurnID: 1, EntryID: "e1", Role: "user", Content: "离线 VPC 禁止公网访问", ConstraintEvent: &dataset.ConstraintEvent{Action: "add", ConstraintID: "c1", Statement: "离线 VPC 禁止公网"}},
		{TurnID: 2, EntryID: "e2", Role: "assistant", Content: "收到。"},
		{TurnID: 3, EntryID: "e3", Role: "assistant", Content: "", ToolCalls: []dataset.ToolCall{{ID: "c1", Name: "read", Arguments: "{}"}}},
		{TurnID: 4, EntryID: "e4", Role: "tool", ToolCallID: "c1", Content: "FROM internal-registry/go:1.23"},
		{TurnID: 5, EntryID: "e5", Role: "assistant", Content: "读取完成。"},
		{TurnID: 6, EntryID: "e6", Role: "user", Content: "继续检查构建脚本。"},
	}
	for _, tr := range turns {
		if err := s.OnTurn(tr); err != nil {
			t.Fatal(err)
		}
	}

	asm1, _, err := s.BuildPrompt("continue", 6)
	if err != nil {
		t.Fatal(err)
	}
	tok1 := asm1.FlattenTokens()
	st1 := sim.Step(tok1)
	if st1.TotalInputTokens < 1024 {
		t.Fatalf("expected base tokens >= 1024, got %d", st1.TotalInputTokens)
	}

	// Verify canonical golden segment order: System -> Ledger -> WorkingSet -> RecentWindow -> Query.
	var kinds []strategy.SegmentKind
	for _, seg := range asm1.Segments {
		kinds = append(kinds, seg.Kind)
	}
	if len(kinds) < 4 || kinds[0] != strategy.SegSystem || kinds[1] != strategy.SegLedger || kinds[len(kinds)-2] != strategy.SegRecentWindow || kinds[len(kinds)-1] != strategy.SegQuery {
		t.Fatalf("unexpected E4-A segment ordering: %v", kinds)
	}

	// Turn 7 stays within the same Epoch (Epoch 0): full previous prompt prefix up to Query must hit cache!
	if err := s.OnTurn(dataset.Turn{TurnID: 7, EntryID: "e7", Role: "tool", ToolCallID: "c2", Content: "docker build -f Dockerfile ."}); err != nil {
		t.Fatal(err)
	}
	asm2, _, err := s.BuildPrompt("continue", 7)
	if err != nil {
		t.Fatal(err)
	}
	tok2 := asm2.FlattenTokens()
	st2 := sim.Step(tok2)
	if st2.CacheReadTokens < 1024 {
		t.Fatalf("expected E4-A within-epoch continuation to hit prefix cache >= 1024, got %+v", st2)
	}
}

func TestHonestB1PreservesFullLinesAndMutatesSlidingPrefix(t *testing.T) {
	cfg := strategy.DefaultConfig()
	cfg.BaseToolsTokens = 1024

	b1 := strategy.NewB1GPCurrent(cfg)
	b1.Reset("You are gp.", 400)

	bigToolOut := strings.Repeat("log line payload check ok\n", 25)
	turns := []dataset.Turn{
		{TurnID: 1, EntryID: "e1", Role: "user", Content: "第一条完整长决策：必须保证在十个以上汉字之后的核心约束语句也不被截断丢失。"},
		{TurnID: 2, EntryID: "e2", Role: "tool", ToolCallID: "tc1", Content: bigToolOut},
		{TurnID: 3, EntryID: "e3", Role: "assistant", Content: "收到。"},
		{TurnID: 4, EntryID: "e4", Role: "user", Content: "第 4 轮"},
		{TurnID: 5, EntryID: "e5", Role: "user", Content: "第 5 轮"},
		{TurnID: 6, EntryID: "e6", Role: "user", Content: "第 6 轮"},
		{TurnID: 7, EntryID: "e7", Role: "user", Content: "第 7 轮"},
	}
	for _, tr := range turns {
		if err := b1.OnTurn(tr); err != nil {
			t.Fatal(err)
		}
	}
	asm, _, err := b1.BuildPrompt("query", 7)
	if err != nil {
		t.Fatal(err)
	}
	joined := ""
	for _, seg := range asm.Segments {
		joined += seg.Content
	}
	if !strings.Contains(joined, "不被截断丢失") {
		t.Fatalf("expected honest B1 compaction to preserve full user constraint text, got:\n%s", joined)
	}
}

func TestE4AWorkingSetBudgetFloorPreventsStarvation(t *testing.T) {
	cfg := strategy.DefaultConfig()
	cfg.Epoch = 16
	cfg.RecentWindow = 4
	cfg.WorkingSetFloorRatio = 0.65

	s := strategy.NewE4A(cfg)
	s.Reset("You are gp.", 1000)

	// Turn 1: early critical decision that must be recalled.
	if err := s.OnTurn(dataset.Turn{
		TurnID: 1, EntryID: "e_early", Role: "user",
		Content: "critical constraint: proto slot 12 is permanently frozen in audit_meta.proto",
	}); err != nil {
		t.Fatal(err)
	}
	// Turns 2..20: fill Epoch 1 with large tool outputs so recentTokens exceeds 900.
	bigTool := strings.Repeat("verbose routine output line from check_runner\n", 18)
	for tid := 2; tid <= 20; tid++ {
		if err := s.OnTurn(dataset.Turn{
			TurnID: tid, EntryID: "e_pad_" + string(rune('a'+tid-2)), Role: "tool",
			ToolCallID: "c", Content: bigTool,
		}); err != nil {
			t.Fatal(err)
		}
	}

	asm, _, err := s.BuildPrompt("which proto slot is frozen in audit_meta.proto?", 20)
	if err != nil {
		t.Fatal(err)
	}
	if asm.WorkingSetTokens == 0 {
		t.Fatalf("expected non-zero WorkingSetTokens under budget floor even when recent window is full, got 0")
	}
	foundEarly := false
	for _, id := range asm.SelectedEntryIDs {
		if id == "e_early" {
			foundEarly = true
			break
		}
	}
	if !foundEarly {
		t.Fatalf("expected e_early to be recalled with WorkingSet budget floor, got %v", asm.SelectedEntryIDs)
	}
}

func TestE4ARecallsMaskedWindowObservationIntoWorkingSet(t *testing.T) {
	cfg := strategy.DefaultConfig()
	cfg.Epoch = 16
	cfg.RecentWindow = 4
	cfg.WorkingSetFloorRatio = 0.65

	s := strategy.NewE4A(cfg)
	s.Reset("You are gp.", 1500)

	// Insert 17 turns so Epoch step-back puts recentStart=0 and freezeBoundary=16.
	// Turn 5 (index 4) is a critical tool observation inside [recentStart, freezeBoundary)
	// that gets masked in SegRecentWindow and must still be eligible for WorkingSet recall.
	for tid := 1; tid <= 17; tid++ {
		tr := dataset.Turn{
			TurnID:  tid,
			EntryID: "e_" + string(rune('a'+tid-1)),
			Role:    "user",
			Content: "routine discussion turn without matching symbol",
		}
		if tid == 5 {
			tr = dataset.Turn{
				TurnID:     5,
				EntryID:    "e_masked_target",
				Role:       "tool",
				ToolCallID: "tc_5",
				Content:    "internal/biz/job_batch.go PrecheckBatchModifyJobs enforces CanEditJobForUpdate",
			}
		}
		if err := s.OnTurn(tr); err != nil {
			t.Fatal(err)
		}
	}

	asm, _, err := s.BuildPrompt("PrecheckBatchModifyJobs internal/biz/job_batch.go", 17)
	if err != nil {
		t.Fatal(err)
	}
	found := false
	for _, id := range asm.SelectedEntryIDs {
		if id == "e_masked_target" {
			found = true
			break
		}
	}
	if !found {
		t.Fatalf("expected masked window observation e_masked_target to be recallable into WorkingSet, got %v", asm.SelectedEntryIDs)
	}
}

func TestE4GateDefersSmallOutputNegativeROISwitch(t *testing.T) {
	cfg := strategy.DefaultConfig()
	cfg.Epoch = 16
	cfg.RecentWindow = 4
	cfg.BaseToolsTokens = 1024
	cfg.MinEpochSavings = 2048

	gate := strategy.NewE4Gate(cfg)
	gate.Reset("You are gp.", 6000)

	// Build a big cached WorkingSet+Recent prefix via initial heavy turns, then feed 20 tiny tool turns.
	for tid := 1; tid <= 12; tid++ {
		content := strings.Repeat("initial large architecture block with context\n", 45)
		if err := gate.OnTurn(dataset.Turn{
			TurnID: tid, EntryID: "e_big_" + string(rune('a'+tid-1)), Role: "tool", ToolCallID: "cb", Content: content,
		}); err != nil {
			t.Fatal(err)
		}
		_, _, _ = gate.BuildPrompt("continue", tid)
	}
	// Now append 24 tiny turns (~15 tokens each) — advancing Epoch on them would break a large prefix for tiny savings.
	negSwitches := 0
	for tid := 13; tid <= 36; tid++ {
		if err := gate.OnTurn(dataset.Turn{
			TurnID: tid, EntryID: "e_tiny_" + string(rune('a'+tid-13)), Role: "tool", ToolCallID: "ct", Content: "ok: 0",
		}); err != nil {
			t.Fatal(err)
		}
		asm, _, err := gate.BuildPrompt("continue", tid)
		if err != nil {
			t.Fatal(err)
		}
		if asm.EpochSwitched && asm.EpochInvalidatedTokens > 0 && asm.EpochSavedTokens < int(0.10*float64(asm.EpochInvalidatedTokens)) {
			negSwitches++
		}
	}
	if negSwitches != 0 {
		t.Fatalf("expected E4-Gate to avoid negative-ROI switches on tiny tool chain, got %d", negSwitches)
	}
}

func TestE4MassHighPressureForcesRelief(t *testing.T) {
	cfg := strategy.DefaultConfig()
	cfg.RecentWindow = 4
	cfg.BaseToolsTokens = 1024
	cfg.SoftWindowRatio = 1.5
	cfg.MinEpochSavings = 1024

	s := strategy.NewE4Mass(cfg)
	s.Reset("You are gp.", 2000)

	switches := 0
	for tid := 1; tid <= 24; tid++ {
		content := strings.Repeat("high volume log payload line for pressure test\n", 25)
		if err := s.OnTurn(dataset.Turn{
			TurnID: tid, EntryID: "e_p_" + string(rune('a'+tid-1)), Role: "tool", ToolCallID: "cp", Content: content,
		}); err != nil {
			t.Fatal(err)
		}
		asm, _, err := s.BuildPrompt("continue", tid)
		if err != nil {
			t.Fatal(err)
		}
		if asm.EpochSwitched {
			switches++
		}
	}
	if switches == 0 {
		t.Fatalf("expected E4-Mass Lyapunov pressure to trigger at least one relief switch under high occupancy")
	}
}

func TestE4ApexSess918000BeatsE4AAndRecallsDoc(t *testing.T) {
	c, err := dataset.LoadFile("../../datasets/real_replay/suite_d_real_07_sess_918000.json")
	if err != nil {
		t.Fatal(err)
	}
	cfg := strategy.DefaultConfig()
	cfg.Epoch = 16
	cfg.BaseToolsTokens = 1024

	runCase := func(s strategy.ContextStrategy) (float64, float64, int, float64) {
		s.Reset(c.SystemPrompt, c.TokenBudget)
		sim := cache.NewSimulator(1024)
		probesByTurn := map[int][]dataset.EvalProbe{}
		for _, p := range c.EvalProbes {
			probesByTurn[p.AtTurn] = append(probesByTurn[p.AtTurn], p)
		}
		var totIn, totRead, neg int
		var antCost, recall float64
		for i, tr := range c.Turns {
			if err := s.OnTurn(tr); err != nil {
				t.Fatal(err)
			}
			ps := probesByTurn[tr.TurnID]
			isLast := i == len(c.Turns)-1
			if (tr.Role == "user" || tr.Role == "tool" || isLast) && len(ps) == 0 {
				asm, _, _ := s.BuildPrompt("continue", tr.TurnID)
				cs := sim.Step(asm.FlattenTokens())
				totIn += cs.TotalInputTokens
				totRead += cs.CacheReadTokens
				antCost += cs.AnthropicCost
				if asm.EpochSwitched && asm.EpochInvalidatedTokens > 0 && asm.EpochSavedTokens < int(0.10*float64(asm.EpochInvalidatedTokens)) {
					neg++
				}
			}
			for _, p := range ps {
				asm, _, _ := s.BuildPrompt(p.Query, tr.TurnID)
				cs := sim.Step(asm.FlattenTokens())
				totIn += cs.TotalInputTokens
				totRead += cs.CacheReadTokens
				antCost += cs.AnthropicCost
				sel := map[string]bool{}
				for _, id := range asm.SelectedEntryIDs {
					sel[id] = true
				}
				hit := 0
				for _, req := range p.RequiredEvidenceEntryIDs {
					if sel[req] {
						hit++
					}
				}
				recall = float64(hit) / float64(len(p.RequiredEvidenceEntryIDs))
			}
		}
		return float64(totRead) / float64(totIn), antCost, neg, recall
	}

	hitA, costA, negA, recA := runCase(strategy.NewE4A(cfg))
	hitX, costX, negX, recX := runCase(strategy.NewE4Apex(cfg))

	if negX != 0 {
		t.Fatalf("expected 0 negative-ROI switches for E4-Apex on sess_918000, got %d (E4-A had %d)", negX, negA)
	}
	if hitX <= hitA || costX >= costA {
		t.Fatalf("expected E4-Apex to strictly beat E4-A on sess_918000: hit %.3f vs %.3f, cost %.1f vs %.1f", hitX, hitA, costX, costA)
	}
	if recX <= recA {
		t.Fatalf("expected E4-Apex to improve recall over E4-A on sess_918000: %.3f vs %.3f", recX, recA)
	}
}

func TestTokenCalibratorRecovers180kPressureFromDeadzone(t *testing.T) {
	var cal strategy.TokenCalibrator
	// Simulate 2 steps with upstream prompt bias (~20,157) and marginal tokenizer scale (~1.1034):
	// step 1: est=67,460 -> actual=94,592
	// step 2: est=87,460 -> actual=116,660 (deltaEst=20,000, deltaActual=22,068 => marginal=1.1034)
	cal.RecordObservedInputTokens(67460, 94592)
	cal.RecordObservedInputTokens(87460, 116660)

	scale := cal.EffectiveScale()
	if scale < 1.10 || scale > 1.11 {
		t.Fatalf("expected marginal TokenScale ~= 1.1034, got %.4f", scale)
	}
	// On a 144k soft limit (80% of 180k): raw 87,460 => rho=0.607 (deadzone), calibrated 116,660 => rho=0.810 (active Lyapunov!).
	softLimit := 144000.0
	rawRho := 87460.0 / softLimit
	calToks := cal.CalibrateContextTokens(87460)
	calRho := float64(calToks) / softLimit
	if rawRho > 0.70 || calRho <= 0.80 {
		t.Fatalf("expected calibration to lift rho from deadzone (%.3f) into active pressure (%.3f)", rawRho, calRho)
	}
}

func TestFrozenHeavyModePreventsTokenScaleJumpRefoldBreak(t *testing.T) {
	// Build a borderline ~2,260-token tool output (passes <= 2400 at scale=1.0, exceeds 2400 at scale=1.1034).
	borderline := strings.Repeat("SELECT job_id, tenant_id FROM tb_job WHERE status = 1;\n", 85)
	tok := tokenizer.Count(borderline)
	if tok <= 2180 || tok > 2400 {
		t.Fatalf("test fixture token count out of borderline range (2180, 2400]: got %d", tok)
	}

	runMode := func(mode strategy.HeavyReevalMode) int {
		cfg := strategy.DefaultConfig()
		cfg.HeavyTokens = 2400
		cfg.HeavyReevalMode = mode
		cfg.EnableCalibration = true
		cfg.MinEpochSavings = 50000 // hold Epoch open so only heavy refolding can break cache

		s := strategy.NewE4Apex(cfg)
		s.Reset("You are gp.", 100000)
		sim := cache.NewSimulator(1024)

		// Turn 1: borderline tool output
		_ = s.OnTurn(dataset.Turn{TurnID: 1, EntryID: "e_border", Role: "tool", ToolCallID: "c_b", Content: borderline})
		asm1, _, _ := s.BuildPrompt("continue", 1)
		_ = sim.Step(asm1.FlattenTokens())

		// Turns 2..4: consume turn 1 so it sits inside [epochCommitStart, n-2) cached verbatim at scale=1.0
		_ = s.OnTurn(dataset.Turn{TurnID: 2, EntryID: "e_a1", Role: "assistant", Content: "analyzed"})
		_ = s.OnTurn(dataset.Turn{TurnID: 3, EntryID: "e_u1", Role: "user", Content: "check next"})
		asm2, _, _ := s.BuildPrompt("continue", 3)
		st2 := sim.Step(asm2.FlattenTokens())

		// Turns 4..6: push TokenScale from 1.0 -> 1.1034 via API usage observations
		s.ObserveAPIUsage(2000, 3000)
		s.ObserveAPIUsage(4000, 5207) // marginal = 2207/2000 = 1.1035

		_ = s.OnTurn(dataset.Turn{TurnID: 4, EntryID: "e_a2", Role: "assistant", Content: "ok"})
		_ = s.OnTurn(dataset.Turn{TurnID: 5, EntryID: "e_u2", Role: "user", Content: "proceed"})
		asm3, _, _ := s.BuildPrompt("continue", 5)
		st3 := sim.Step(asm3.FlattenTokens())

		// Return cache drop relative to st2's full prefix
		if st3.CacheReadTokens < st2.CacheReadTokens {
			return st2.CacheReadTokens - st3.CacheReadTokens
		}
		return 0
	}

	dynDrop := runMode(strategy.HeavyModeDynamic)
	frzDrop := runMode(strategy.HeavyModeFrozen)
	hysDrop := runMode(strategy.HeavyModeHysteresis)

	if dynDrop == 0 {
		t.Fatalf("expected Dynamic mode to suffer mid-epoch boundary refold drop on 1.1035x jump, got 0")
	}
	if frzDrop != 0 || hysDrop != 0 {
		t.Fatalf("expected Frozen & Hysteresis modes to have 0 refold drop, got frozen=%d hysteresis=%d (dynamic=%d)", frzDrop, hysDrop, dynDrop)
	}
}
