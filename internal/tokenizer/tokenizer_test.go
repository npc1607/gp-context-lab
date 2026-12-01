package tokenizer_test

import (
	"strings"
	"testing"

	"github.com/npc1607/gp-context-lab/internal/tokenizer"
)

func TestCodeAwareSymbolWeightingOutperformsBytesDiv4OnCode(t *testing.T) {
	goCode := strings.Repeat(`if err := uc.repo.FindJobsForExport(ctx, tenantID, &req); err != nil { return nil, fmt.Errorf("err: %w", err) }`+"\n", 80)
	bytesDiv4 := len(goCode) / 4
	est := tokenizer.EstimateCodeAware(goCode)
	cnt := tokenizer.Count(goCode)

	if est <= bytesDiv4 {
		t.Fatalf("expected symbol-aware EstimateCodeAware (%d) > bytes/4 (%d) on dense Go code", est, bytesDiv4)
	}
	if cnt <= bytesDiv4 {
		t.Fatalf("expected Count (%d) > bytes/4 (%d) on dense Go code", cnt, bytesDiv4)
	}
}

func TestEncodeLineBoundaryPreservesPrefixLCP(t *testing.T) {
	prefix := "[tool#e1] SELECT a, b, c FROM tb_job WHERE id = 1;\n"
	full := prefix + "[assistant#e2] ok\n"
	tPref := tokenizer.Encode(prefix)
	tFull := tokenizer.Encode(full)
	if len(tFull) <= len(tPref) {
		t.Fatalf("expected full tokens > prefix tokens")
	}
	for i := range tPref {
		if tPref[i] != tFull[i] {
			t.Fatalf("prefix LCP broken at token %d: %d != %d", i, tPref[i], tFull[i])
		}
	}
}
