package tokenizer

import (
	"hash/fnv"
	"strings"
	"unicode"
)

// Encode splits text into deterministic subword-like chunks and hashes each chunk to an integer ID.
// It mirrors gp's code-density symbol-aware token granularity per line (preserving strict turn/line prefix LCP):
//   - ASCII alnum: ~4 chars/token
//   - ASCII whitespace: ~6 chars/token
//   - ASCII symbols/punctuation: ~3/4 token per symbol
//   - Non-ASCII (e.g., CJK): ~2/3 token per rune
func Encode(text string) []int {
	if text == "" {
		return nil
	}
	tokens := make([]int, 0, len(text)/3+1)
	var cur strings.Builder
	var spaceRun, symCount, nonASCIICount int
	flushWord := func() {
		if cur.Len() == 0 {
			return
		}
		s := cur.String()
		cur.Reset()
		// Split long ASCII chunks (~4 chars per subword) to mirror BPE token granularity.
		if isASCIIAlnumString(s) && len(s) > 4 {
			for i := 0; i < len(s); i += 4 {
				end := i + 4
				if end > len(s) {
					end = len(s)
				}
				tokens = append(tokens, hashToken(s[i:end]))
			}
			return
		}
		tokens = append(tokens, hashToken(s))
	}
	flushSpace := func() {
		if spaceRun == 0 {
			return
		}
		nTok := (spaceRun + 5) / 6
		for i := 0; i < nTok; i++ {
			tokens = append(tokens, hashToken("sp"))
		}
		spaceRun = 0
	}

	for _, r := range text {
		switch {
		case r <= unicode.MaxASCII && (unicode.IsLetter(r) || unicode.IsDigit(r) || r == '_'):
			flushSpace()
			cur.WriteRune(r)
		case r == '\n':
			flushWord()
			flushSpace()
			tokens = append(tokens, hashToken("\n"))
			// Reset sub-line modulo counters at newline boundaries so appending new lines/turns never alters prior prefix tokens.
			symCount = 0
			nonASCIICount = 0
		case r <= unicode.MaxASCII && unicode.IsSpace(r):
			flushWord()
			spaceRun++
		case r >= 0x80:
			flushWord()
			flushSpace()
			nonASCIICount++
			if nonASCIICount%3 != 0 {
				tokens = append(tokens, int(r)|0x40000000)
			}
		default:
			flushWord()
			flushSpace()
			symCount++
			if symCount%4 != 0 {
				tokens = append(tokens, hashToken(string(r)))
			}
		}
	}
	flushWord()
	flushSpace()
	return tokens
}

// Count returns the estimated token length of text (aligned with Encode for exact simulator consistency).
func Count(text string) int {
	return len(Encode(text))
}

// EstimateCodeAware mirrors gp's EstimateTextTokens for Go/SQL/JSON/CJK mixed text.
func EstimateCodeAware(text string) int {
	if text == "" {
		return 0
	}
	var asciiWord, asciiSpace, asciiSym, nonASCIICount int
	for _, r := range text {
		if r >= 0x80 {
			nonASCIICount++
			continue
		}
		switch {
		case (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '_':
			asciiWord++
		case r == ' ' || r == '\t' || r == '\n' || r == '\r':
			asciiSpace++
		default:
			asciiSym++
		}
	}
	tokens := (asciiWord+3)/4 + (asciiSpace+5)/6 + (asciiSym*3+3)/4 + (nonASCIICount*2+2)/3
	if tokens < 1 {
		return 1
	}
	return tokens
}

// PadTokens builds a deterministic synthetic token sequence of length n (used to simulate base tool schemas).
func PadTokens(prefix string, n int) []int {
	if n <= 0 {
		return nil
	}
	out := make([]int, n)
	base := hashToken(prefix)
	for i := 0; i < n; i++ {
		out[i] = base ^ (i + 1)*2654435761
	}
	return out
}

func isASCIIAlnumString(s string) bool {
	for i := 0; i < len(s); i++ {
		c := s[i]
		if !((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_') {
			return false
		}
	}
	return true
}

func hashToken(s string) int {
	h := fnv.New64a()
	_, _ = h.Write([]byte(s))
	// Keep positive 31-bit non-CJK range.
	return int(h.Sum64() & 0x3fffffff)
}
