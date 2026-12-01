package cache

import "math"

// PricingObjective selects which provider cost function the 1D DP minimizes.
type PricingObjective int

const (
	ObjectiveAnthropic PricingObjective = iota
	ObjectiveOpenAI
)

// TurnCostUnit holds token counts of a single conversation turn for DP simulation.
type TurnCostUnit struct {
	RawTokens    int
	MaskedTokens int // equals RawTokens if not maskable
	Maskable    bool
}

// StepSpec describes one LLM request step in a trajectory.
type StepSpec struct {
	NumTurns     int  // number of turns visible at this step (prefix of turns slice)
	BaseTokens   int  // system + tools + ledger tokens (invariant prefix)
	QueryTokens  int  // trailing query tokens
	WSTokens     int  // working-set tokens if an epoch commit occurs at this step
	ForceBreak   bool // true if this step has a non-continue query that rebuilds WorkingSet
}

// OracleDPResult summarizes the exact 1D DP optimal schedule vs B0 and fixed-epoch baselines.
type OracleDPResult struct {
	TotalInputTokens int
	CacheReadTokens  int
	AnthropicCost    float64
	OpenAICost       float64
	CommitSteps      []int
	NumSwitches      int
}

func objectiveCost(st TurnCacheStats, obj PricingObjective) float64 {
	if obj == ObjectiveOpenAI {
		return st.OpenAICost
	}
	return st.AnthropicCost
}

// SolvePrefixMaskingDP computes the exact 1D segmented DP optimal Epoch schedule
// under full-history append-only observation masking (gp production model: [0..b) masked, [b..n) verbatim).
// Each commit at step i fixes freeze boundary b(i) = max(0, NumTurns(i) - recentKeep).
func SolvePrefixMaskingDP(
	turns []TurnCostUnit,
	steps []StepSpec,
	recentKeep int,
	minCacheTokens int,
	obj PricingObjective,
	fixedStride int, // if > 0, evaluates fixed-stride commits instead of optimal DP
) OracleDPResult {
	m := len(steps)
	if m == 0 {
		return OracleDPResult{}
	}
	if recentKeep < 0 {
		recentKeep = 0
	}

	// Prefix sums of raw and masked turn tokens for O(1) range queries.
	n := len(turns)
	prefRaw := make([]int, n+1)
	prefMask := make([]int, n+1)
	for i := 0; i < n; i++ {
		prefRaw[i+1] = prefRaw[i] + turns[i].RawTokens
		prefMask[i+1] = prefMask[i] + turns[i].MaskedTokens
	}

	// Precompute first maskable turn index at or after each index k.
	nextMaskable := make([]int, n+1)
	nextMaskable[n] = n
	for i := n - 1; i >= 0; i-- {
		if turns[i].Maskable && turns[i].MaskedTokens != turns[i].RawTokens {
			nextMaskable[i] = i
		} else {
			nextMaskable[i] = nextMaskable[i+1]
		}
	}

	boundaryAt := func(stepIdx int) int {
		b := steps[stepIdx].NumTurns - recentKeep
		if b < 0 {
			return 0
		}
		if b > n {
			return n
		}
		return b
	}

	// promptTokens(b, r) = Base + Masked[0..b) + Raw[b..NumTurns(r)) + Query(r).
	promptTokens := func(b, r int) int {
		nt := steps[r].NumTurns
		if b > nt {
			b = nt
		}
		return steps[r].BaseTokens + prefMask[b] + (prefRaw[nt] - prefRaw[b]) + steps[r].QueryTokens
	}

	// If fixedStride > 0, simulate fixed-stride schedule directly.
	if fixedStride > 0 {
		var res OracleDPResult
		curB := 0
		prevPrefix := 0
		lastEpoch := -1
		for r := 0; r < m; r++ {
			nt := steps[r].NumTurns
			ep := 0
			if nt > 0 {
				ep = (nt - 1) / fixedStride
			}
			newB := curB
			if ep != lastEpoch && r > 0 {
				candB := (ep) * fixedStride
				if nt-candB < recentKeep && candB >= fixedStride {
					// keep monotonic freeze boundary
				}
				if candB > newB {
					newB = candB
				}
			}
			tot := promptTokens(newB, r)
			var lcp int
			if r == 0 {
				lcp = 0
			} else if newB == curB {
				lcp = prevPrefix
			} else {
				firstDiff := nextMaskable[curB]
				if firstDiff >= newB {
					lcp = prevPrefix
				} else {
					lcp = steps[r].BaseTokens + prefMask[curB] + (prefRaw[firstDiff] - prefRaw[curB])
				}
			}
			if newB != curB && r > 0 {
				res.NumSwitches++
				res.CommitSteps = append(res.CommitSteps, r)
			}
			curB = newB
			lastEpoch = ep
			st := ComputeTurnStats(tot, lcp, minCacheTokens)
			res.TotalInputTokens += st.TotalInputTokens
			res.CacheReadTokens += st.CacheReadTokens
			res.AnthropicCost += st.AnthropicCost
			res.OpenAICost += st.OpenAICost
			prevPrefix = tot - steps[r].QueryTokens
		}
		return res
	}

	// Exact 1D DP: dp[i] = min cost over steps [0..i] with commit at step i (boundary b(i)).
	const inf = math.MaxFloat64 / 4
	dp := make([]float64, m)
	parent := make([]int, m)
	for i := 0; i < m; i++ {
		dp[i] = inf
		parent[i] = -1
	}

	// Step 0 starts with boundary b(0) (usually 0).
	tot0 := promptTokens(boundaryAt(0), 0)
	st0 := ComputeTurnStats(tot0, 0, minCacheTokens)
	dp[0] = objectiveCost(st0, obj)

	for i := 0; i < m; i++ {
		if dp[i] >= inf {
			continue
		}
		bi := boundaryAt(i)
		appendCost := 0.0
		prevPref := promptTokens(bi, i) - steps[i].QueryTokens

		for j := i + 1; j < m; j++ {
			bj := boundaryAt(j)
			// Switch at step j from bi -> bj (using accumulated appendCost for i+1..j-1).
			var lcpSwitch int
			firstDiff := nextMaskable[bi]
			if bj <= bi || firstDiff >= bj {
				lcpSwitch = prevPref
			} else {
				lcpSwitch = steps[j].BaseTokens + prefMask[bi] + (prefRaw[firstDiff] - prefRaw[bi])
			}
			totJ := promptTokens(bj, j)
			stSwitch := ComputeTurnStats(totJ, lcpSwitch, minCacheTokens)
			cand := dp[i] + appendCost + objectiveCost(stSwitch, obj)
			if cand < dp[j] {
				dp[j] = cand
				parent[j] = i
			}

			// Extend append-only segment to include step j for future j' > j.
			totAppendJ := promptTokens(bi, j)
			stAppendJ := ComputeTurnStats(totAppendJ, prevPref, minCacheTokens)
			appendCost += objectiveCost(stAppendJ, obj)
			prevPref = totAppendJ - steps[j].QueryTokens
		}
	}

	// Close out tail from last commit i to m-1 without switching.
	bestTotal := inf
	bestLast := 0
	for i := 0; i < m; i++ {
		if dp[i] >= inf {
			continue
		}
		bi := boundaryAt(i)
		tailCost := 0.0
		prevPref := promptTokens(bi, i) - steps[i].QueryTokens
		for r := i + 1; r < m; r++ {
			totR := promptTokens(bi, r)
			stR := ComputeTurnStats(totR, prevPref, minCacheTokens)
			tailCost += objectiveCost(stR, obj)
			prevPref = totR - steps[r].QueryTokens
		}
		if dp[i]+tailCost < bestTotal {
			bestTotal = dp[i] + tailCost
			bestLast = i
		}
	}

	// Reconstruct optimal commit sequence and exact aggregate stats.
	var commits []int
	for cur := bestLast; cur >= 0; cur = parent[cur] {
		commits = append(commits, cur)
	}
	for l, r := 0, len(commits)-1; l < r; l, r = l+1, r-1 {
		commits[l], commits[r] = commits[r], commits[l]
	}

	return replayPrefixCommits(turns, steps, commits, recentKeep, minCacheTokens)
}

func replayPrefixCommits(turns []TurnCostUnit, steps []StepSpec, commits []int, recentKeep, minCacheTokens int) OracleDPResult {
	m := len(steps)
	n := len(turns)
	prefRaw := make([]int, n+1)
	prefMask := make([]int, n+1)
	for i := 0; i < n; i++ {
		prefRaw[i+1] = prefRaw[i] + turns[i].RawTokens
		prefMask[i+1] = prefMask[i] + turns[i].MaskedTokens
	}
	nextMaskable := make([]int, n+1)
	nextMaskable[n] = n
	for i := n - 1; i >= 0; i-- {
		if turns[i].Maskable && turns[i].MaskedTokens != turns[i].RawTokens {
			nextMaskable[i] = i
		} else {
			nextMaskable[i] = nextMaskable[i+1]
		}
	}
	isCommit := make([]bool, m)
	for _, c := range commits {
		if c >= 0 && c < m {
			isCommit[c] = true
		}
	}

	var res OracleDPResult
	curB := 0
	prevPref := 0
	for r := 0; r < m; r++ {
		nt := steps[r].NumTurns
		newB := curB
		if isCommit[r] && r > 0 {
			b := nt - recentKeep
			if b < 0 {
				b = 0
			}
			if b > newB {
				newB = b
			}
		}
		tot := steps[r].BaseTokens + prefMask[newB] + (prefRaw[nt] - prefRaw[newB]) + steps[r].QueryTokens
		lcp := 0
		if r > 0 {
			if newB == curB {
				lcp = prevPref
			} else {
				firstDiff := nextMaskable[curB]
				if firstDiff >= newB {
					lcp = prevPref
				} else {
					lcp = steps[r].BaseTokens + prefMask[curB] + (prefRaw[firstDiff] - prefRaw[curB])
				}
			}
		}
		if newB != curB {
			res.NumSwitches++
			res.CommitSteps = append(res.CommitSteps, r)
		}
		curB = newB
		st := ComputeTurnStats(tot, lcp, minCacheTokens)
		res.TotalInputTokens += st.TotalInputTokens
		res.CacheReadTokens += st.CacheReadTokens
		res.AnthropicCost += st.AnthropicCost
		res.OpenAICost += st.OpenAICost
		prevPref = tot - steps[r].QueryTokens
	}
	return res
}

// SolveWindowEpochDP computes the exact 1D segmented DP optimal Epoch schedule
// under E4-A's window-eviction + WorkingSet model:
// Prompt = Base(System+Ledger) + WorkingSet(wsTokens at commit) + RecentWindow[commitTurn..n) + Query.
// Each commit at step i sets recentStart = max(0, NumTurns(i) - recentKeep).
func SolveWindowEpochDP(
	turns []TurnCostUnit,
	steps []StepSpec,
	recentKeep int,
	minCacheTokens int,
	obj PricingObjective,
) OracleDPResult {
	m := len(steps)
	if m == 0 {
		return OracleDPResult{}
	}
	if recentKeep < 0 {
		recentKeep = 0
	}
	n := len(turns)
	prefRaw := make([]int, n+1)
	for i := 0; i < n; i++ {
		prefRaw[i+1] = prefRaw[i] + turns[i].RawTokens
	}

	commitTurnAt := func(stepIdx int) int {
		ct := steps[stepIdx].NumTurns - recentKeep
		if ct < 0 {
			return 0
		}
		if ct > n {
			return n
		}
		return ct
	}

	promptTokens := func(commitIdx, r int) int {
		ct := commitTurnAt(commitIdx)
		nt := steps[r].NumTurns
		if ct > nt {
			ct = nt
		}
		ws := steps[commitIdx].WSTokens
		if ct == 0 {
			ws = 0
		}
		return steps[r].BaseTokens + ws + (prefRaw[nt] - prefRaw[ct]) + steps[r].QueryTokens
	}

	const inf = math.MaxFloat64 / 4
	dp := make([]float64, m)
	parent := make([]int, m)
	for i := 0; i < m; i++ {
		dp[i] = inf
		parent[i] = -1
	}

	tot0 := promptTokens(0, 0)
	dp[0] = objectiveCost(ComputeTurnStats(tot0, 0, minCacheTokens), obj)

	for i := 0; i < m; i++ {
		if dp[i] >= inf {
			continue
		}
		cti := commitTurnAt(i)
		appendCost := 0.0
		prevPref := promptTokens(i, i) - steps[i].QueryTokens

		for j := i + 1; j < m; j++ {
			// At step j, if we switch commit to j, LCP drops to BaseTokens (if WS or RecentStart changed).
			ctj := commitTurnAt(j)
			lcpSwitch := steps[j].BaseTokens
			if ctj == cti && !steps[j].ForceBreak {
				lcpSwitch = prevPref
			}
			totJ := promptTokens(j, j)
			stSwitch := ComputeTurnStats(totJ, lcpSwitch, minCacheTokens)
			cand := dp[i] + appendCost + objectiveCost(stSwitch, obj)
			if cand < dp[j] {
				dp[j] = cand
				parent[j] = i
			}

			// Append step j without switching commit.
			totApp := promptTokens(i, j)
			lcpApp := prevPref
			if steps[j].ForceBreak && cti > 0 {
				lcpApp = steps[j].BaseTokens
			}
			stApp := ComputeTurnStats(totApp, lcpApp, minCacheTokens)
			appendCost += objectiveCost(stApp, obj)
			prevPref = totApp - steps[j].QueryTokens
		}
	}

	bestTotal := inf
	bestLast := 0
	for i := 0; i < m; i++ {
		if dp[i] >= inf {
			continue
		}
		cti := commitTurnAt(i)
		tailCost := 0.0
		prevPref := promptTokens(i, i) - steps[i].QueryTokens
		for r := i + 1; r < m; r++ {
			totR := promptTokens(i, r)
			lcpR := prevPref
			if steps[r].ForceBreak && cti > 0 {
				lcpR = steps[r].BaseTokens
			}
			stR := ComputeTurnStats(totR, lcpR, minCacheTokens)
			tailCost += objectiveCost(stR, obj)
			prevPref = totR - steps[r].QueryTokens
		}
		if dp[i]+tailCost < bestTotal {
			bestTotal = dp[i] + tailCost
			bestLast = i
		}
	}

	var commits []int
	for cur := bestLast; cur >= 0; cur = parent[cur] {
		commits = append(commits, cur)
	}
	for l, r := 0, len(commits)-1; l < r; l, r = l+1, r-1 {
		commits[l], commits[r] = commits[r], commits[l]
	}

	isCommit := make([]bool, m)
	for _, c := range commits {
		isCommit[c] = true
	}

	var res OracleDPResult
	curCommit := 0
	prevPref := 0
	for r := 0; r < m; r++ {
		prevCommit := curCommit
		switched := false
		if isCommit[r] && r > 0 {
			if commitTurnAt(r) > commitTurnAt(prevCommit) {
				res.NumSwitches++
				res.CommitSteps = append(res.CommitSteps, r)
			}
			curCommit = r
			switched = true
		}
		tot := promptTokens(curCommit, r)
		lcp := 0
		if r > 0 {
			if switched && (commitTurnAt(curCommit) > commitTurnAt(prevCommit) || steps[r].ForceBreak) {
				lcp = steps[r].BaseTokens
			} else if steps[r].ForceBreak && commitTurnAt(curCommit) > 0 {
				lcp = steps[r].BaseTokens
			} else {
				lcp = prevPref
			}
		}
		st := ComputeTurnStats(tot, lcp, minCacheTokens)
		res.TotalInputTokens += st.TotalInputTokens
		res.CacheReadTokens += st.CacheReadTokens
		res.AnthropicCost += st.AnthropicCost
		res.OpenAICost += st.OpenAICost
		prevPref = tot - steps[r].QueryTokens
	}
	return res
}
