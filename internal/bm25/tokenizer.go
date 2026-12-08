package bm25

import (
	"strings"
	"unicode"
	"unicode/utf8"
)

// Tokenize breaks source code or a natural-language search query into normalized
// code-aware search tokens.

func Tokenize(text string) []string {
	if text == "" {
		return nil
	}
	//⭐⭐why convertin text to runes(i.e. to charas and their respective unicodes): In Go, indexing a string (text[i]) returns raw bytes (which splits multi-byte characters like é or — in half), whereas []rune(text) gives us whole characters so unicode.IsUpper/IsLower and seg[i-1]/seg[i+1] lookahead work safely on any file.
	runes := []rune(text)
	var tokens []string

	// Step 1: Scan across the input to extract raw identifier runs (letters, digits, '_').
	// Everything else (spaces, '/', '.', ':', '-', brackets, operators) acts as a separator.
	n := len(runes)
	i := 0
	for i < n {
		if !isIdentRune(runes[i]) {
			i++
			continue
		}

		start := i
		for i < n && isIdentRune(runes[i]) {
			i++
		}
		rawIdent := runes[start:i]

		// Trim leading/trailing underscores (e.g. "__init__" -> "init", "_helper" -> "helper").
		rawIdent = trimUnderscores(rawIdent)
		if len(rawIdent) == 0 {
			continue
		}

		// Step 2: Split the raw identifier on '_' (snake_case) and camelCase/acronym/digit boundaries.
		subParts := splitIdentifier(rawIdent)

		// Step 3: Lowercase and keep sub-tokens with length >= 2 (skipping 1-char noise like 'i', 'x').
		for _, part := range subParts {
			if utf8.RuneCountInString(part) >= 2 {
				tokens = append(tokens, part)
			}
		}

		// Step 4: If the identifier was compound (>= 2 sub-parts, e.g. camelCase, snake_case, or "v2"),
		// also retain the full lowercased identifier so exact symbol queries get a direct match boost.
		if len(subParts) >= 2 {
			fullLower := strings.ToLower(string(rawIdent))
			if utf8.RuneCountInString(fullLower) >= 2 {
				tokens = append(tokens, fullLower)
			}
		}
	}

	return tokens
}

// isIdentRune reports whether r can be part of a raw code identifier.
func isIdentRune(r rune) bool {
	return unicode.IsLetter(r) || unicode.IsDigit(r) || r == '_'
}

// trimUnderscores strips leading and trailing '_' from a rune slice without allocating.
func trimUnderscores(r []rune) []rune {
	for len(r) > 0 && r[0] == '_' {
		r = r[1:]
	}
	for len(r) > 0 && r[len(r)-1] == '_' {
		r = r[:len(r)-1]
	}
	return r
}

// splitIdentifier splits one cleaned identifier (like "parseHTTP2_Response")
// into lowercased sub-parts (["parse", "http", "2", "response"]).
func splitIdentifier(ident []rune) []string {
	var parts []string

	// First split on '_' boundaries for snake_case.
	segStart := 0
	for i := 0; i <= len(ident); i++ {
		if i == len(ident) || ident[i] == '_' {
			if i > segStart {
				parts = appendCamelAndDigitParts(parts, ident[segStart:i])
			}
			segStart = i + 1
		}
	}

	return parts
}

// appendCamelAndDigitParts splits a contiguous alphanumeric segment (no underscores)
// on the 4 code-naming boundary rules and appends lowercased parts to dst.
func appendCamelAndDigitParts(dst []string, seg []rune) []string {
	if len(seg) == 0 {
		return dst
	}

	partStart := 0
	for i := 1; i < len(seg); i++ {
		prev := seg[i-1]
		curr := seg[i]

		// Rule A: lower -> UPPER (e.g. "reclaim|Orphaned")
		lowerToUpper := unicode.IsLower(prev) && unicode.IsUpper(curr)

		// Rule B: UPPER -> UPPER + lower (e.g. "HTTP|Server", keeping "HTTP" intact)
		acronymToWord := unicode.IsUpper(prev) && unicode.IsUpper(curr) &&
			i+1 < len(seg) && unicode.IsLower(seg[i+1])

		// Rule C: Letter -> Digit (e.g. "sha|256")
		letterToDigit := unicode.IsLetter(prev) && unicode.IsDigit(curr)

		// Rule D: Digit -> Letter (e.g. "256|Hash")
		digitToLetter := unicode.IsDigit(prev) && unicode.IsLetter(curr)

		if lowerToUpper || acronymToWord || letterToDigit || digitToLetter {
			dst = append(dst, strings.ToLower(string(seg[partStart:i])))
			partStart = i
		}
	}

	// Emit the final trailing segment.
	dst = append(dst, strings.ToLower(string(seg[partStart:])))
	return dst
}
