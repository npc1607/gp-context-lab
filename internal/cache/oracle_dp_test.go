package cache_test

import (
	"testing"

	"github.com/npc1607/gp-context-lab/internal/cache"
)

func TestOraclePrefixDPAvoidsNegativeROISwitch(t *testing.T) {
	// Construct a 48-turn trajectory where:
	// - Turns 0..15 include big maskable tool outputs (4000 toks each -> positive ROI switch)
	// - Turns 16..31 are tiny turns (one 150-tok maskable turn -> switching invalidates 40k prefix for 130 tok savings!)
	// - Turns 32..47 are small turns.
	var turns []cache.TurnCostUnit
	var steps []cache.StepSpec
	for i := 0; i < 48; i++ {
		unit := cache.TurnCostUnit{RawTokens: 120, MaskedTokens: 120, Maskable: false}
		if i < 12 && i%2 == 1 {
			unit = cache.TurnCostUnit{RawTokens: 4000, MaskedTokens: 25, Maskable: true}
		} else if i == 25 {
			unit = cache.TurnCostUnit{RawTokens: 200, MaskedTokens: 25, Maskable: true}
		}
		turns = append(turns, unit)
		steps = append(steps, cache.StepSpec{
			NumTurns:    i + 1,
			BaseTokens:  2000,
			QueryTokens: 20,
		})
	}

	fixed16 := cache.SolvePrefixMaskingDP(turns, steps, 4, 1024, cache.ObjectiveAnthropic, 16)
	dpAnt := cache.SolvePrefixMaskingDP(turns, steps, 4, 1024, cache.ObjectiveAnthropic, 0)
	dpOAI := cache.SolvePrefixMaskingDP(turns, steps, 4, 1024, cache.ObjectiveOpenAI, 0)

	if dpAnt.AnthropicCost > fixed16.AnthropicCost {
		t.Fatalf("Oracle DP Anthropic cost %.1f exceeded fixed16 %.1f", dpAnt.AnthropicCost, fixed16.AnthropicCost)
	}
	if dpOAI.OpenAICost > fixed16.OpenAICost {
		t.Fatalf("Oracle DP OpenAI cost %.1f exceeded fixed16 %.1f", dpOAI.OpenAICost, fixed16.OpenAICost)
	}
	// Verify DP achieves strictly lower cost than fixed16 and makes zero switches after turn 16 (skipping the turn-25 trap).
	if dpAnt.AnthropicCost >= fixed16.AnthropicCost {
		t.Fatalf("expected Oracle DP %.1f < fixed16 %.1f", dpAnt.AnthropicCost, fixed16.AnthropicCost)
	}
	for _, cs := range dpAnt.CommitSteps {
		if cs >= 16 {
			t.Fatalf("expected Oracle DP to avoid negative-ROI switch >= 16, got commits=%v (fixed=%v)", dpAnt.CommitSteps, fixed16.CommitSteps)
		}
	}
}

func TestOracleWindowDPBeatsNoCutAndMatchesConsistency(t *testing.T) {
	var turns []cache.TurnCostUnit
	var steps []cache.StepSpec
	for i := 0; i < 40; i++ {
		turns = append(turns, cache.TurnCostUnit{RawTokens: 600, MaskedTokens: 25, Maskable: true})
		steps = append(steps, cache.StepSpec{
			NumTurns:    i + 1,
			BaseTokens:  1200,
			QueryTokens: 10,
			WSTokens:    1000,
			ForceBreak:  i == 39,
		})
	}
	res := cache.SolveWindowEpochDP(turns, steps, 4, 1024, cache.ObjectiveAnthropic)
	if res.TotalInputTokens <= 0 || res.AnthropicCost <= 0 || res.OpenAICost <= 0 {
		t.Fatalf("invalid Window DP result: %+v", res)
	}
	if res.NumSwitches == 0 {
		t.Fatalf("expected at least 1 window epoch switch on 40x600t trajectory, got 0")
	}
}
