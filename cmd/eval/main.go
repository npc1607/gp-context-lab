package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"sort"
	"strconv"
	"strings"

	"github.com/npc1607/gp-context-lab/internal/cache"
	"github.com/npc1607/gp-context-lab/internal/dataset"
	"github.com/npc1607/gp-context-lab/internal/index"
	"github.com/npc1607/gp-context-lab/internal/metrics"
	"github.com/npc1607/gp-context-lab/internal/report"
	"github.com/npc1607/gp-context-lab/internal/strategy"
	"github.com/npc1607/gp-context-lab/internal/tokenizer"
)

func main() {
	var (
		datasetsDir     = flag.String("datasets", "./datasets", "directory containing benchmark json cases")
		strategiesFlag  = flag.String("strategies", "all", "comma-separated strategy names or 'all'")
		extractorFlag   = flag.String("extractor", "heuristic", "entity/ledger extraction mode: heuristic | oracle")
		includeSample   = flag.Bool("include-sample", false, "include sample-multihop-case.json in evaluation")
		cacheMinTokens  = flag.Int("cache-min-tokens", 1024, "minimum prefix length threshold for Prompt Caching")
		baseToolsTokens = flag.Int("base-tools-tokens", 1024, "synthetic system/tools schema prefix tokens")
		alphaFlag       = flag.Float64("alpha", 0.75, "PPR damping/teleport parameter alpha")
		lambdaFlag      = flag.Float64("lambda", 0.70, "MMR relevance-diversity tradeoff lambda")
		etaFlag         = flag.Float64("eta", 0.50, "token-cost normalization exponent eta")
		decayFlag       = flag.Float64("decay", 0.50, "ACT-R power-law decay exponent d")
		epochFlag       = flag.Int("epoch", 8, "epoch stride for frozen observation masking in E4")
		wsFloorFlag     = flag.Float64("ws-floor", 0.65, "minimum fraction of token_budget reserved for WorkingSet")
		epochsSweep     = flag.String("epochs", "", "optional comma-separated epoch curve sweep (e.g. 8,12,16,24,32)")
		horizonFlag     = flag.Float64("horizon", 16.0, "base Ski-Rental break-even horizon H0 in turns")
		minSavingsFlag  = flag.Int("min-savings", 2048, "minimum reclaimable token mass for adaptive epoch commit")
		heavyTokensFlag = flag.Int("heavy-tokens", 2400, "tool output token threshold for heavy-hitter admission control")
		heavyDigestFlag = flag.Int("heavy-digest", 420, "target condensed digest token cap for heavy hitters")
		heavyModeFlag   = flag.String("heavy-mode", "frozen", "heavy-hitter re-eval mode on TokenScale updates: frozen | dynamic | hysteresis")
		softWindowFlag  = flag.Float64("soft-window", 2.0, "soft recent-window multiplier of token_budget for Lyapunov pressure")
		pressureGamma   = flag.Float64("pressure-gamma", 3.0, "nonlinear Lyapunov spatial pressure gain")
		enableCalibFlag = flag.Bool("calibration", true, "enable closed-loop input_tokens marginal EMA calibration")
		apiBiasFlag     = flag.Int("api-bias", 0, "simulated upstream API prompt overhead bias tokens")
		apiScaleFlag    = flag.Float64("api-scale", 1.0, "simulated upstream API marginal tokenizer scale (>= 1.0)")
		ablateCalibFlag = flag.Bool("ablate-calibration", false, "run closed-loop calibration and TokenScale-jump boundary-refold ablations")
		showOracle      = flag.Bool("oracle-dp", true, "compute and display 1D segmented DP Oracle lower bounds")
		sweepAdaptive   = flag.Bool("sweep-adaptive", false, "run sensitivity sweeps for adaptive epoch and heavy-hitter hyperparameters")
		calibratePath   = flag.String("calibrate-e2e", "", "optional path to e2e JSON report to calibrate tokenizer vs real API input_tokens")
		outPath         = flag.String("out", "", "optional JSON report output path")
	)
	flag.Parse()

	cases, err := dataset.LoadDir(*datasetsDir, *includeSample)
	if err != nil {
		fmt.Fprintf(os.Stderr, "failed to load datasets: %v\n", err)
		os.Exit(1)
	}
	if len(cases) == 0 {
		fmt.Fprintf(os.Stderr, "no benchmark cases found in %s\n", *datasetsDir)
		os.Exit(1)
	}

	cfg := strategy.DefaultConfig()
	cfg.Alpha = *alphaFlag
	cfg.Lambda = *lambdaFlag
	cfg.Eta = *etaFlag
	cfg.ACTRDecay = *decayFlag
	cfg.Epoch = *epochFlag
	cfg.WorkingSetFloorRatio = *wsFloorFlag
	cfg.BaseToolsTokens = *baseToolsTokens
	cfg.BreakEvenHorizon = *horizonFlag
	cfg.MinEpochSavings = *minSavingsFlag
	cfg.HeavyTokens = *heavyTokensFlag
	cfg.HeavyDigestTokens = *heavyDigestFlag
	cfg.SoftWindowRatio = *softWindowFlag
	cfg.PressureGamma = *pressureGamma
	cfg.EnableCalibration = *enableCalibFlag
	cfg.APIBiasTokens = *apiBiasFlag
	cfg.APIMarginalScale = *apiScaleFlag
	switch strings.ToLower(strings.TrimSpace(*heavyModeFlag)) {
	case string(strategy.HeavyModeDynamic):
		cfg.HeavyReevalMode = strategy.HeavyModeDynamic
	case string(strategy.HeavyModeHysteresis):
		cfg.HeavyReevalMode = strategy.HeavyModeHysteresis
	default:
		cfg.HeavyReevalMode = strategy.HeavyModeFrozen
	}
	if strings.EqualFold(*extractorFlag, string(index.ModeOracle)) {
		cfg.ExtractorMode = index.ModeOracle
	} else {
		cfg.ExtractorMode = index.ModeHeuristic
	}

	selectedStrategies := buildStrategies(*strategiesFlag, cfg)
	if len(selectedStrategies) == 0 {
		fmt.Fprintf(os.Stderr, "no matching strategies for %q\n", *strategiesFlag)
		os.Exit(1)
	}

	fmt.Printf("Loaded %d benchmark cases | extractor=%s | cache_min_tokens=%d | base_tools_tokens=%d\n\n",
		len(cases), cfg.ExtractorMode, *cacheMinTokens, *baseToolsTokens)

	if *calibratePath != "" {
		if err := runTokenizerCalibration(*calibratePath, cases, cfg); err != nil {
			fmt.Fprintf(os.Stderr, "calibration failed: %v\n", err)
			os.Exit(1)
		}
		return
	}

	if strings.TrimSpace(*epochsSweep) != "" {
		runEpochSweep(*epochsSweep, *strategiesFlag, cases, cfg, *cacheMinTokens)
		return
	}

	if *sweepAdaptive {
		runAdaptiveSensitivitySweep(cases, cfg, *cacheMinTokens)
		return
	}

	if *ablateCalibFlag {
		runCalibrationAndBoundaryAblation(cases, cfg, *cacheMinTokens)
		return
	}

	results := make([]report.StrategyResult, 0, len(selectedStrategies)+1)
	for _, strat := range selectedStrategies {
		res := runStrategy(strat, cases, cfg, *cacheMinTokens)
		results = append(results, res)
	}
	if *showOracle && strings.EqualFold(strings.TrimSpace(*strategiesFlag), "all") {
		oracleWin := computeOracleWindowDP(cases, cfg, *cacheMinTokens)
		results = append(results, oracleWin)
	}
	report.ComputeRelativeCosts(results)
	report.PrintTable(os.Stdout, results)
	if *showOracle {
		printPrefixOracleSummary(cases, cfg, *cacheMinTokens)
	}

	if *outPath != "" {
		if err := report.WriteJSON(*outPath, results); err != nil {
			fmt.Fprintf(os.Stderr, "failed to write JSON report: %v\n", err)
			os.Exit(1)
		}
		fmt.Printf("\nReport written to %s\n", *outPath)
	}
}

func buildStrategies(spec string, cfg strategy.Config) []strategy.ContextStrategy {
	all := []strategy.ContextStrategy{
		strategy.NewB0Full(cfg),
		strategy.NewB1GPCurrent(cfg),
		strategy.NewB2NaiveRAG(cfg),
		strategy.NewE1MMR(cfg),
		strategy.NewE1KDPP(cfg),
		strategy.NewE2PPR(cfg),
		strategy.NewE2Heat(cfg),
		strategy.NewE3(cfg),
		strategy.NewE4A(cfg),
		strategy.NewE4B(cfg),
		strategy.NewE4Clean(cfg),
		strategy.NewE4Gate(cfg),
		strategy.NewE4Mass(cfg),
		strategy.NewE4Apex(cfg),
		strategy.NewE5Surprisal(cfg),
	}
	if strings.EqualFold(strings.TrimSpace(spec), "all") || strings.TrimSpace(spec) == "" {
		return all
	}
	want := make(map[string]bool)
	for _, part := range strings.Split(spec, ",") {
		p := strings.TrimSpace(strings.ToLower(part))
		if p != "" {
			want[p] = true
		}
	}
	var out []strategy.ContextStrategy
	for _, s := range all {
		if want[strings.ToLower(s.Name())] {
			out = append(out, s)
		}
	}
	return out
}

func runStrategy(strat strategy.ContextStrategy, cases []dataset.Case, cfg strategy.Config, minCacheTokens int) report.StrategyResult {
	res := report.StrategyResult{
		Strategy: strat.Name(),
	}
	var latencies []float64
	sim := cache.NewSimulator(minCacheTokens)
	obs, isObs := strat.(strategy.UsageObserver)
	hasNoise := cfg.APIBiasTokens > 0 || cfg.APIMarginalScale > 1.0

	for _, c := range cases {
		strat.Reset(c.SystemPrompt, c.TokenBudget)
		sim.Reset()

		probesByTurn := make(map[int][]dataset.EvalProbe)
		for _, p := range c.EvalProbes {
			probesByTurn[p.AtTurn] = append(probesByTurn[p.AtTurn], p)
		}

		for i, turn := range c.Turns {
			if err := strat.OnTurn(turn); err != nil {
				fmt.Fprintf(os.Stderr, "[%s/%s] OnTurn error: %v\n", strat.Name(), c.CaseID, err)
				continue
			}

			// Simulate an LLM request at every user turn or tool response turn (mirroring ReAct loop steps).
			isLastTurn := i == len(c.Turns)-1
			_, hasProbe := probesByTurn[turn.TurnID]
			if turn.Role == "user" || turn.Role == "tool" || isLastTurn {
				if !hasProbe {
					asm, bm, err := strat.BuildPrompt("continue", turn.TurnID)
					if err == nil {
						latencies = append(latencies, bm.TotalMs)
						cs := sim.Step(asm.FlattenTokens())
						accumulateCache(&res, c.Suite, cs, asm)
						if isObs && hasNoise {
							obs.ObserveAPIUsage(cs.TotalInputTokens, strategy.SimulateAPIInputTokens(cs.TotalInputTokens, cfg.APIBiasTokens, cfg.APIMarginalScale))
						}
					}
				}
			}

			for _, probe := range probesByTurn[turn.TurnID] {
				asm, bm, err := strat.BuildPrompt(probe.Query, turn.TurnID)
				if err != nil {
					fmt.Fprintf(os.Stderr, "[%s/%s/%s] BuildPrompt error: %v\n", strat.Name(), c.CaseID, probe.ProbeID, err)
					continue
				}
				latencies = append(latencies, bm.TotalMs)
				cs := sim.Step(asm.FlattenTokens())
				accumulateCache(&res, c.Suite, cs, asm)
				if isObs && hasNoise {
					obs.ObserveAPIUsage(cs.TotalInputTokens, strategy.SimulateAPIInputTokens(cs.TotalInputTokens, cfg.APIBiasTokens, cfg.APIMarginalScale))
				}

				pm := metrics.EvalLayer1(
					c, probe,
					asm.SelectedEntryIDs,
					asm.PollutedEntryIDs,
					asm.WorkingSetTokens,
					asm.WorkingSetCands,
					bm.TotalMs,
				)
				res.ProbeDetails = append(res.ProbeDetails, pm)
			}
		}
	}
	res.AggregateSuiteMetrics(latencies)
	return res
}

func accumulateCache(res *report.StrategyResult, suite dataset.SuiteType, cs cache.TurnCacheStats, asm strategy.PromptAssembly) {
	res.TotalInputTokens += cs.TotalInputTokens
	res.TotalLCPTokens += cs.LCPTokens
	res.TotalCacheReadTokens += cs.CacheReadTokens
	res.AnthropicCostIndex += cs.AnthropicCost
	res.OpenAICostIndex += cs.OpenAICost
	if asm.EpochSwitched {
		res.TotalEpochSwitches++
		if asm.EpochInvalidatedTokens > 0 && asm.EpochSavedTokens < int(0.10*float64(asm.EpochInvalidatedTokens)) {
			res.NegROISwitches++
		}
	}
	if suite == dataset.SuiteReplay {
		res.SuiteDInputTokens += cs.TotalInputTokens
		res.SuiteDCacheReadTokens += cs.CacheReadTokens
		res.SuiteDAnthropicCost += cs.AnthropicCost
		res.SuiteDOpenAICost += cs.OpenAICost
	}
}

func runEpochSweep(spec, stratSpec string, cases []dataset.Case, baseCfg strategy.Config, minCacheTokens int) {
	fmt.Println("Epoch Sensitivity Curve:")
	fmt.Printf("%-6s | %-8s | %-7s | %-7s | %-7s | %-9s | %-8s | %-8s\n",
		"Epoch", "Strategy", "SuiteA%", "SuiteD%", "TokDrop", "D-Cache%", "D-CostDp", "p95(ms)")
	fmt.Println("-----------------------------------------------------------------------------------")
	for _, part := range strings.Split(spec, ",") {
		ep, err := strconv.Atoi(strings.TrimSpace(part))
		if err != nil || ep <= 0 {
			continue
		}
		cfg := baseCfg
		cfg.Epoch = ep
		b0 := runStrategy(strategy.NewB0Full(cfg), cases, cfg, minCacheTokens)
		b1 := runStrategy(strategy.NewB1GPCurrent(cfg), cases, cfg, minCacheTokens)
		_ = b1
		strats := buildStrategies(stratSpec, cfg)
		var results []report.StrategyResult
		results = append(results, b0)
		for _, s := range strats {
			if s.Name() == "B0" {
				continue
			}
			results = append(results, runStrategy(s, cases, cfg, minCacheTokens))
		}
		report.ComputeRelativeCosts(results)
		for _, r := range results {
			if r.Strategy == "B0" {
				continue
			}
			fmt.Printf("%-6d | %-8s | %6.1f%% | %6.1f%% | %6.1f%% | %8.1f%% | %7.1f%% | %7.2f\n",
				ep, r.Strategy, r.SuiteAMultihopRecall*100, r.SuiteDRecall*100, r.TokenDropVsB0*100,
				r.SuiteDCacheHitRatio*100, r.SuiteDCostVsB0*100, r.LatencyP95Ms)
		}
	}
}

func runTokenizerCalibration(e2ePath string, cases []dataset.Case, cfg strategy.Config) error {
	raw, err := os.ReadFile(e2ePath)
	if err != nil {
		return err
	}
	var e2e []struct {
		Strategy string `json:"strategy"`
		Probes   []struct {
			CaseID   string `json:"case_id"`
			ProbeID  string `json:"probe_id"`
			GenUsage struct {
				InputTokens int `json:"input_tokens"`
			} `json:"gen_usage"`
		} `json:"probes"`
	}
	if err := json.Unmarshal(raw, &e2e); err != nil {
		return err
	}

	caseMap := make(map[string]dataset.Case, len(cases))
	for _, c := range cases {
		caseMap[c.CaseID] = c
	}

	// Disable synthetic base tools padding so we compare pure prompt text tokens directly.
	cfg.BaseToolsTokens = 0
	var relErrors, ratios []float64
	var estSum, realSum float64
	for _, sr := range e2e {
		// Skip B1 if baselines.go changed after the e2e JSON was recorded; check B0, B2, E4-A, E4-B which are unchanged.
		if sr.Strategy == "B1" {
			continue
		}
		strats := buildStrategies(sr.Strategy, cfg)
		if len(strats) == 0 {
			continue
		}
		strat := strats[0]
		probeMap := make(map[string]int)
		for _, p := range sr.Probes {
			if p.GenUsage.InputTokens > 0 {
				probeMap[p.CaseID+"/"+p.ProbeID] = p.GenUsage.InputTokens
			}
		}
		var sEst, sReal float64
		var sErrs []float64
		for _, c := range cases {
			strat.Reset(c.SystemPrompt, c.TokenBudget)
			byTurn := make(map[int][]dataset.EvalProbe)
			for _, p := range c.EvalProbes {
				byTurn[p.AtTurn] = append(byTurn[p.AtTurn], p)
			}
			for _, t := range c.Turns {
				_ = strat.OnTurn(t)
				for _, p := range byTurn[t.TurnID] {
					realTok, ok := probeMap[c.CaseID+"/"+p.ProbeID]
					if !ok {
						continue
					}
					asm, _, err := strat.BuildPrompt(p.Query, t.TurnID)
					if err != nil {
						continue
					}
					estTok := 0
					for _, seg := range asm.Segments {
						if strings.TrimSpace(seg.Content) != "" {
							estTok += tokenizer.Count(seg.Content) + 4
						}
					}
					ratio := float64(estTok) / float64(realTok)
					relErr := math.Abs(float64(estTok-realTok)) / float64(realTok)
					ratios = append(ratios, ratio)
					relErrors = append(relErrors, relErr)
					sErrs = append(sErrs, relErr)
					estSum += float64(estTok)
					realSum += float64(realTok)
					sEst += float64(estTok)
					sReal += float64(realTok)
				}
			}
		}
		sort.Float64s(sErrs)
		if len(sErrs) > 0 {
			fmt.Printf("  %-6s (%2d probes): est/real = %.3fx | median_err = %.1f%% | p95_err = %.1f%%\n",
				sr.Strategy, len(sErrs), sEst/sReal, sErrs[len(sErrs)/2]*100, sErrs[int(0.95*float64(len(sErrs)-1))]*100)
		}
	}
	if len(ratios) == 0 {
		return fmt.Errorf("no matching probes found")
	}
	sort.Float64s(ratios)
	sort.Float64s(relErrors)
	var sumErr, sumRatio float64
	for i := range ratios {
		sumRatio += ratios[i]
		sumErr += relErrors[i]
	}
	n := len(ratios)
	fmt.Printf("Tokenizer Calibration against %s (%d probes):\n", e2ePath, n)
	fmt.Printf("  Total Estimated / Real InputTokens : %.0f / %.0f (overall ratio = %.3fx)\n", estSum, realSum, estSum/realSum)
	fmt.Printf("  Mean Ratio (est/real)              : %.3fx (median = %.3fx)\n", sumRatio/float64(n), ratios[n/2])
	fmt.Printf("  Mean Absolute Relative Error (MAPE): %.1f%% (median = %.1f%%, p95 = %.1f%%)\n",
		sumErr/float64(n)*100, relErrors[n/2]*100, relErrors[int(0.95*float64(n-1))]*100)
	return nil
}

func buildCaseDPSpecs(c dataset.Case, cfg strategy.Config) ([]cache.TurnCostUnit, []cache.StepSpec) {
	turns := make([]cache.TurnCostUnit, len(c.Turns))
	for i, t := range c.Turns {
		rawStr := fmt.Sprintf("[%s#%s] %s\n", t.Role, t.EntryID, t.RenderText())
		rawTok := tokenizer.Count(rawStr)
		maskable := t.Role == "tool" && (len(t.Content) > 400 || strings.Count(t.Content, "\n") > 8)
		maskTok := rawTok
		if maskable {
			lines := strings.Count(t.Content, "\n") + 1
			ph := fmt.Sprintf("[已折叠历史工具输出: call_id=%s | 原文 %d 行 / %dB]", t.ToolCallID, lines, len(t.Content))
			maskStr := fmt.Sprintf("[%s#%s] %s\n", t.Role, t.EntryID, ph)
			maskTok = tokenizer.Count(maskStr)
		}
		turns[i] = cache.TurnCostUnit{
			RawTokens:    rawTok,
			MaskedTokens: maskTok,
			Maskable:    maskable,
		}
	}

	baseToks := tokenizer.Count(c.SystemPrompt) + cfg.BaseToolsTokens
	wsTarget := int(float64(c.TokenBudget) * cfg.WorkingSetFloorRatio)
	probesByTurn := make(map[int][]dataset.EvalProbe)
	for _, p := range c.EvalProbes {
		probesByTurn[p.AtTurn] = append(probesByTurn[p.AtTurn], p)
	}

	var steps []cache.StepSpec
	contToks := tokenizer.Count("continue")
	for i, t := range c.Turns {
		isLast := i == len(c.Turns)-1
		ps := probesByTurn[t.TurnID]
		if (t.Role == "user" || t.Role == "tool" || isLast) && len(ps) == 0 {
			steps = append(steps, cache.StepSpec{
				NumTurns:    i + 1,
				BaseTokens:  baseToks,
				QueryTokens: contToks,
				WSTokens:    wsTarget,
			})
		}
		for _, p := range ps {
			steps = append(steps, cache.StepSpec{
				NumTurns:    i + 1,
				BaseTokens:  baseToks,
				QueryTokens: tokenizer.Count(p.Query),
				WSTokens:    wsTarget,
				ForceBreak:  true,
			})
		}
	}
	return turns, steps
}

func computeOracleWindowDP(cases []dataset.Case, cfg strategy.Config, minCacheTokens int) report.StrategyResult {
	res := report.StrategyResult{
		Strategy: "Oracle-Win-DP",
	}
	for _, c := range cases {
		turns, steps := buildCaseDPSpecs(c, cfg)
		dp := cache.SolveWindowEpochDP(turns, steps, cfg.RecentWindow, minCacheTokens, cache.ObjectiveAnthropic)
		res.TotalInputTokens += dp.TotalInputTokens
		res.TotalCacheReadTokens += dp.CacheReadTokens
		res.AnthropicCostIndex += dp.AnthropicCost
		res.OpenAICostIndex += dp.OpenAICost
		res.TotalEpochSwitches += dp.NumSwitches
		if c.Suite == dataset.SuiteReplay {
			res.HasSuiteD = true
			res.SuiteDInputTokens += dp.TotalInputTokens
			res.SuiteDCacheReadTokens += dp.CacheReadTokens
			res.SuiteDAnthropicCost += dp.AnthropicCost
			res.SuiteDOpenAICost += dp.OpenAICost
		}
	}
	res.AggregateSuiteMetrics(nil)
	return res
}

func printPrefixOracleSummary(cases []dataset.Case, cfg strategy.Config, minCacheTokens int) {
	var b0Ant, b0OAI, fxAnt, fxOAI, dpAnt, dpOAI float64
	var b0Tok, fxTok, dpTok, fxRead, dpRead, fxSw, dpSw int
	stride := cfg.Epoch
	if stride <= 0 {
		stride = 16
	}
	for _, c := range cases {
		turns, steps := buildCaseDPSpecs(c, cfg)
		// B0: fixedStride = len(turns)+100 (never masks)
		rB0 := cache.SolvePrefixMaskingDP(turns, steps, cfg.RecentWindow, minCacheTokens, cache.ObjectiveAnthropic, len(turns)+100)
		rFx := cache.SolvePrefixMaskingDP(turns, steps, cfg.RecentWindow, minCacheTokens, cache.ObjectiveAnthropic, stride)
		rDpAnt := cache.SolvePrefixMaskingDP(turns, steps, cfg.RecentWindow, minCacheTokens, cache.ObjectiveAnthropic, 0)
		rDpOAI := cache.SolvePrefixMaskingDP(turns, steps, cfg.RecentWindow, minCacheTokens, cache.ObjectiveOpenAI, 0)

		b0Tok += rB0.TotalInputTokens
		b0Ant += rB0.AnthropicCost
		b0OAI += rB0.OpenAICost

		fxTok += rFx.TotalInputTokens
		fxRead += rFx.CacheReadTokens
		fxAnt += rFx.AnthropicCost
		fxOAI += rFx.OpenAICost
		fxSw += rFx.NumSwitches

		dpTok += rDpAnt.TotalInputTokens
		dpRead += rDpAnt.CacheReadTokens
		dpAnt += rDpAnt.AnthropicCost
		dpOAI += rDpOAI.OpenAICost
		dpSw += rDpAnt.NumSwitches
	}
	if b0Ant <= 0 || b0OAI <= 0 || b0Tok <= 0 {
		return
	}
	fmt.Printf("\nFull-History Prefix-Masking Oracle Bound (gp production model, recentKeep=%d):\n", cfg.RecentWindow)
	fmt.Printf("  %-20s | TokDrop=%5.1f%% | CacheHit=%5.1f%% | AntCostDp=%6.1f%% | OAICostDp=%6.1f%% | Switches=%d\n",
		fmt.Sprintf("Prefix-Epoch=%d", stride),
		(1.0-float64(fxTok)/float64(b0Tok))*100,
		float64(fxRead)/float64(fxTok)*100,
		(1.0-fxAnt/b0Ant)*100,
		(1.0-fxOAI/b0OAI)*100,
		fxSw,
	)
	fmt.Printf("  %-20s | TokDrop=%5.1f%% | CacheHit=%5.1f%% | AntCostDp=%6.1f%% | OAICostDp=%6.1f%% | Switches=%d\n",
		"Oracle-Prefix-DP",
		(1.0-float64(dpTok)/float64(b0Tok))*100,
		float64(dpRead)/float64(dpTok)*100,
		(1.0-dpAnt/b0Ant)*100,
		(1.0-dpOAI/b0OAI)*100,
		dpSw,
	)
}

func runAdaptiveSensitivitySweep(cases []dataset.Case, baseCfg strategy.Config, minCacheTokens int) {
	b0 := runStrategy(strategy.NewB0Full(baseCfg), cases, baseCfg, minCacheTokens)
	printRow := func(label string, r report.StrategyResult) {
		results := []report.StrategyResult{b0, r}
		report.ComputeRelativeCosts(results)
		res := results[1]
		fmt.Printf("  %-22s | SuiteA=%5.1f%% | SuiteD=%5.1f%% | Contam=%5.1f%% | TokDrop=%5.1f%% | CacheHit=%5.1f%% | AntDp=%6.1f%% | OAIDp=%6.1f%% | Neg/Sw=%d/%d | p95=%.2fms\n",
			label,
			res.SuiteAMultihopRecall*100,
			res.SuiteDRecall*100,
			res.SuiteBContamination*100,
			res.TokenDropVsB0*100,
			res.SimulatedCacheHitRatio*100,
			res.AnthropicCostVsB0*100,
			res.OpenAICostVsB0*100,
			res.NegROISwitches,
			res.TotalEpochSwitches,
			res.LatencyP95Ms,
		)
	}

	fmt.Println("=== Sensitivity Sweep: BreakEvenHorizon H0 (E4-Gate) ===")
	for _, h := range []float64{8, 12, 16, 24, 32} {
		cfg := baseCfg
		cfg.BreakEvenHorizon = h
		printRow(fmt.Sprintf("H0=%.0f", h), runStrategy(strategy.NewE4Gate(cfg), cases, cfg, minCacheTokens))
	}

	fmt.Println("\n=== Sensitivity Sweep: MinEpochSavings M_min (E4-Gate) ===")
	for _, m := range []int{512, 1024, 2048, 4096, 6144} {
		cfg := baseCfg
		cfg.MinEpochSavings = m
		printRow(fmt.Sprintf("M_min=%d", m), runStrategy(strategy.NewE4Gate(cfg), cases, cfg, minCacheTokens))
	}

	fmt.Println("\n=== Sensitivity Sweep: HeavyTokens Threshold (E4-Apex) ===")
	for _, ht := range []int{800, 1200, 1600, 2400, 4000} {
		cfg := baseCfg
		cfg.HeavyTokens = ht
		printRow(fmt.Sprintf("HeavyTokens=%d", ht), runStrategy(strategy.NewE4Apex(cfg), cases, cfg, minCacheTokens))
	}

	fmt.Println("\n=== Sensitivity Sweep: SoftWindowRatio (E4-Mass) ===")
	for _, sw := range []float64{1.2, 1.5, 2.0, 3.0, 4.0} {
		cfg := baseCfg
		cfg.SoftWindowRatio = sw
		printRow(fmt.Sprintf("SoftWindow=%.1fx", sw), runStrategy(strategy.NewE4Mass(cfg), cases, cfg, minCacheTokens))
	}
}

func runCalibrationAndBoundaryAblation(cases []dataset.Case, baseCfg strategy.Config, minCacheTokens int) {
	b0 := runStrategy(strategy.NewB0Full(baseCfg), cases, baseCfg, minCacheTokens)

	fmt.Println("=== 1. Closed-Loop API input_tokens Calibration Ablation (under Bias + Marginal Scale Noise) ===")
	for _, noise := range []struct {
		label string
		bias  int
		scale float64
	}{
		{"bias=1500, scale=1.1034x", 1500, 1.1034},
		{"bias=2500, scale=1.2500x", 2500, 1.2500},
	} {
		fmt.Printf("\nNoise Profile: %s\n", noise.label)
		for _, calib := range []bool{false, true} {
			cfg := baseCfg
			cfg.APIBiasTokens = noise.bias
			cfg.APIMarginalScale = noise.scale
			cfg.EnableCalibration = calib
			cfg.HeavyReevalMode = strategy.HeavyModeFrozen
			strat := strategy.NewE4Apex(cfg)
			r := runStrategy(strat, cases, cfg, minCacheTokens)
			results := []report.StrategyResult{b0, r}
			report.ComputeRelativeCosts(results)
			res := results[1]
			calLabel := "Uncalibrated"
			if calib {
				calLabel = "Calibrated  "
			}
			fmt.Printf("  %-14s | SuiteD=%5.1f%% | TokDrop=%5.1f%% | CacheHit=%5.1f%% | AntDp=%6.1f%% | OAIDp=%6.1f%% | Neg/Sw=%d/%d | p95=%.2fms\n",
				calLabel, res.SuiteDRecall*100, res.TokenDropVsB0*100, res.SimulatedCacheHitRatio*100,
				res.AnthropicCostVsB0*100, res.OpenAICostVsB0*100, res.NegROISwitches, res.TotalEpochSwitches, res.LatencyP95Ms)
		}
	}

	fmt.Println("\n=== 2. TokenScale Step-Jump (1.0 -> 1.1034x at 60% Progress) Boundary-Refold Ablation (Lab E4-Apex) ===")
	runStepJumpLab := func(mode strategy.HeavyReevalMode) {
		cfg := baseCfg
		cfg.EnableCalibration = true
		cfg.HeavyReevalMode = mode
		strat := strategy.NewE4Apex(cfg)
		sim := cache.NewSimulator(minCacheTokens)

		var totalIn, totalRead, midDrops, switches int
		var antCost, oaiCost float64
		for _, c := range cases {
			strat.Reset(c.SystemPrompt, c.TokenBudget)
			sim.Reset()
			jumpIdx := len(c.Turns) * 60 / 100
			prevRead := 0
			for i, turn := range c.Turns {
				_ = strat.OnTurn(turn)
				isLast := i == len(c.Turns)-1
				if turn.Role == "user" || turn.Role == "tool" || isLast {
					asm, _, err := strat.BuildPrompt("continue", turn.TurnID)
					if err != nil {
						continue
					}
					cs := sim.Step(asm.FlattenTokens())
					totalIn += cs.TotalInputTokens
					totalRead += cs.CacheReadTokens
					antCost += cs.AnthropicCost
					oaiCost += cs.OpenAICost
					if asm.EpochSwitched {
						switches++
					} else if prevRead >= 2048 && cs.CacheReadTokens < int(float64(prevRead)*0.85) {
						midDrops++
					}
					prevRead = cs.CacheReadTokens

					// Before jumpIdx: 1.0x; from jumpIdx onward: 1.1034x marginal scale + bias.
					scale := 1.0
					bias := 0
					if i >= jumpIdx {
						scale = 1.1034
						bias = 1500
					}
					strat.ObserveAPIUsage(cs.TotalInputTokens, strategy.SimulateAPIInputTokens(cs.TotalInputTokens, bias, scale))
				}
			}
		}
		fmt.Printf("  Mode=%-10s | AvgTok/Step=%5d | CacheHit=%5.1f%% | AntDp=%6.1f%% | OAIDp=%6.1f%% | MidEpochDrops=%2d | EpochSw=%d\n",
			mode, totalIn/maxInt(1, len(cases)), float64(totalRead)/float64(maxInt(1, totalIn))*100,
			(1.0-antCost/b0.AnthropicCostIndex)*100, (1.0-oaiCost/b0.OpenAICostIndex)*100, midDrops, switches)
	}
	for _, m := range []strategy.HeavyReevalMode{strategy.HeavyModeDynamic, strategy.HeavyModeFrozen, strategy.HeavyModeHysteresis} {
		runStepJumpLab(m)
	}

	fmt.Println("\n=== 3. Full-History Prefix Model (gp Turn-137 Equivalent) TokenScale Jump (1.0 -> 1.1034x) Ablation ===")
	runStepJumpPrefix := func(mode strategy.HeavyReevalMode) {
		sim := cache.NewSimulator(minCacheTokens)
		var totalIn, totalRead, retroRefolds, worstDropToks, stepCnt int
		var antCost, oaiCost, b0Ant, b0OAI float64
		worstStepHit := 1.0

		for _, c := range cases {
			simB0 := cache.NewSimulator(minCacheTokens)
			sim.Reset()
			// Choose jump step 6 turns after the first borderline tool turn (2175 < tok <= 2400) so it sits
			// inside the active [boundary, n-3) cached prefix when TokenScale jumps 1.0 -> 1.1034.
			jumpIdx := len(c.Turns) * 60 / 100
			for idx, tk := range c.Turns {
				if tk.Role == "tool" {
					tCnt := tokenizer.Count(tk.RenderText())
					if tCnt > int(float64(baseCfg.HeavyTokens)/1.1034) && tCnt <= baseCfg.HeavyTokens && idx+6 < len(c.Turns) {
						jumpIdx = idx + 6
						break
					}
				}
			}
			frozenHeavy := make(map[int]bool)
			var curScale float64 = 1.0
			prevRead := 0
			prevBoundary := 0

			for n := 1; n <= len(c.Turns); n++ {
				tr := c.Turns[n-1]
				if tr.Role != "user" && tr.Role != "tool" && n != len(c.Turns) {
					continue
				}
				stepCnt++
				// B0 baseline
				var b0Buf strings.Builder
				b0Buf.WriteString(c.SystemPrompt)
				for k := 0; k < n; k++ {
					b0Buf.WriteString(fmt.Sprintf("[%s#%s] %s\n", c.Turns[k].Role, c.Turns[k].EntryID, c.Turns[k].RenderText()))
				}
				b0Toks := append(tokenizer.PadTokens("sys", baseCfg.BaseToolsTokens), tokenizer.Encode(b0Buf.String())...)
				b0St := simB0.Step(b0Toks)
				b0Ant += b0St.AnthropicCost
				b0OAI += b0St.OpenAICost

				// Full-history prefix with wide Epoch stride=48 (modeling adaptive long Epoch)
				// and post-consumption heavy folding under mode.
				boundary := ((n - 1) / 48) * 48
				if n-boundary < baseCfg.RecentWindow && boundary >= 48 {
					boundary -= 48
				}
				if jumpIdx < boundary+6 {
					boundary = prevBoundary // keep boundary open through jump step to isolate refold behavior
				}
				if n-1 >= jumpIdx {
					curScale = 1.1034
				}

				var pBuf strings.Builder
				pBuf.WriteString(c.SystemPrompt)
				refoldedThisStep := 0
				for k := 0; k < n; k++ {
					tk := c.Turns[k]
					body := tk.RenderText()
					if k < boundary && tk.Role == "tool" && (len(tk.Content) > 400 || strings.Count(tk.Content, "\n") > 8) {
						body = fmt.Sprintf("[已折叠历史工具输出: call_id=%s]", tk.ToolCallID)
					} else if k >= boundary && k < n-2 && tk.Role == "tool" {
						tok := tokenizer.Count(body)
						wasHeavy := frozenHeavy[k]
						heavy := false
						switch mode {
						case strategy.HeavyModeDynamic:
							heavy = float64(tok)*curScale > float64(baseCfg.HeavyTokens)
							if heavy && k < n-3 && n-1 == jumpIdx && float64(tok) <= float64(baseCfg.HeavyTokens) {
								refoldedThisStep++
							}
						case strategy.HeavyModeFrozen:
							if v, ok := frozenHeavy[k]; ok {
								heavy = v
							} else {
								heavy = float64(tok)*curScale > float64(baseCfg.HeavyTokens)
								frozenHeavy[k] = heavy
							}
						case strategy.HeavyModeHysteresis:
							if v, ok := frozenHeavy[k]; ok {
								if v {
									heavy = true
								} else if float64(tok)*curScale > float64(baseCfg.HeavyTokens)*1.25 {
									heavy = true
									frozenHeavy[k] = true
								}
							} else {
								heavy = float64(tok)*curScale > float64(baseCfg.HeavyTokens)
								frozenHeavy[k] = heavy
							}
						}
						_ = wasHeavy
						if heavy {
							body = fmt.Sprintf("[重尾结构摘要: call_id=%s | %d tokens]", tk.ToolCallID, tok)
						}
					}
					pBuf.WriteString(fmt.Sprintf("[%s#%s] %s\n", tk.Role, tk.EntryID, body))
				}
				pToks := append(tokenizer.PadTokens("sys", baseCfg.BaseToolsTokens), tokenizer.Encode(pBuf.String())...)
				cs := sim.Step(pToks)
				totalIn += cs.TotalInputTokens
				totalRead += cs.CacheReadTokens
				antCost += cs.AnthropicCost
				oaiCost += cs.OpenAICost
				retroRefolds += refoldedThisStep
				if refoldedThisStep > 0 && prevRead > cs.CacheReadTokens {
					drop := prevRead - cs.CacheReadTokens
					if drop > worstDropToks {
						worstDropToks = drop
					}
					ratio := float64(cs.CacheReadTokens) / float64(cs.TotalInputTokens)
					if ratio < worstStepHit {
						worstStepHit = ratio
					}
				}
				prevRead = cs.CacheReadTokens
				prevBoundary = boundary
			}
		}
		fmt.Printf("  PrefixMode=%-10s | AvgTok=%5d | CacheHit=%5.1f%% | AntDp=%5.1f%% | OAIDp=%5.1f%% | RetroRefolds=%d | MaxDropToks=%5d | JumpHit=%5.1f%%\n",
			mode, totalIn/maxInt(1, stepCnt), float64(totalRead)/float64(maxInt(1, totalIn))*100,
			(1.0-antCost/b0Ant)*100, (1.0-oaiCost/b0OAI)*100, retroRefolds, worstDropToks, worstStepHit*100)
	}
	for _, m := range []strategy.HeavyReevalMode{strategy.HeavyModeDynamic, strategy.HeavyModeFrozen, strategy.HeavyModeHysteresis} {
		runStepJumpPrefix(m)
	}
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
