package cache

// TurnCacheStats captures per-request token counts, LCP cache hit metrics, and normalized USD-equivalent costs.
type TurnCacheStats struct {
	TotalInputTokens int
	LCPTokens        int
	CacheReadTokens  int
	CacheWriteTokens int
	UncachedTokens   int
	AnthropicCost    float64 // Normalized cost index (c_base = 1.0): uncached*1.0 + write*1.25 + read*0.10
	OpenAICost       float64 // Normalized cost index (c_base = 1.0): uncached*1.0 + read*0.25
}

// Simulator computes exact token-level Longest Common Prefix (LCP) across consecutive LLM requests.
type Simulator struct {
	MinCacheTokens int
	prevTokens     []int
	hasPrev        bool
}

// NewSimulator creates a Prompt Caching simulator with the specified minimum cacheable prefix length (default 1024).
func NewSimulator(minCacheTokens int) *Simulator {
	if minCacheTokens <= 0 {
		minCacheTokens = 1024
	}
	return &Simulator{MinCacheTokens: minCacheTokens}
}

// Reset clears previous request prefix state for a new conversation replay.
func (s *Simulator) Reset() {
	s.prevTokens = nil
	s.hasPrev = false
}

// ComputeTurnStats computes exact cache hit/write/uncached counts and Anthropic/OpenAI costs
// given total prompt tokens and Longest Common Prefix (LCP) tokens with the preceding request.
func ComputeTurnStats(total, lcp, minCacheTokens int) TurnCacheStats {
	if minCacheTokens <= 0 {
		minCacheTokens = 1024
	}
	if lcp < 0 {
		lcp = 0
	}
	if lcp > total {
		lcp = total
	}
	readToks := 0
	if lcp >= minCacheTokens {
		readToks = lcp
	}
	uncached := total - readToks

	// Anthropic-style cache write adds +0.25x (total 1.25x) on newly written cache tokens.
	writeToks := 0
	if total >= minCacheTokens && uncached > 0 {
		writeToks = uncached
	}

	anthropicCost := float64(uncached)*1.0 + float64(writeToks)*0.25 + float64(readToks)*0.10
	openAICost := float64(uncached)*1.0 + float64(readToks)*0.25

	return TurnCacheStats{
		TotalInputTokens: total,
		LCPTokens:        lcp,
		CacheReadTokens:  readToks,
		CacheWriteTokens: writeToks,
		UncachedTokens:   uncached,
		AnthropicCost:    anthropicCost,
		OpenAICost:       openAICost,
	}
}

// Step evaluates a serialized prompt token sequence against the immediately preceding request.
func (s *Simulator) Step(tokens []int) TurnCacheStats {
	total := len(tokens)
	lcp := 0
	if s.hasPrev {
		limit := len(s.prevTokens)
		if total < limit {
			limit = total
		}
		for i := 0; i < limit; i++ {
			if s.prevTokens[i] != tokens[i] {
				break
			}
			lcp++
		}
	}

	stats := ComputeTurnStats(total, lcp, s.MinCacheTokens)

	s.prevTokens = append(s.prevTokens[:0], tokens...)
	s.hasPrev = true

	return stats
}
