package ast

import (
	"bufio"
	"bytes"
	"context"
	"io"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"strings"
)

const (
	// DefaultMaxFileSizeBytes skips oversized generated/minified files (1 MiB).
	DefaultMaxFileSizeBytes int64 = 1 << 20
	// DefaultWalkBufferSize controls backpressure on the walked-file channel.
	DefaultWalkBufferSize = 128
)

var defaultSkipDirs = map[string]struct{}{
	".git":         {},
	".heuresis":    {},
	"node_modules": {},
	"vendor":       {},
	"dist":         {},
	"build":        {},
	"target":       {},
	"__pycache__":  {},
	".venv":        {},
	"venv":         {},
	".next":        {},
	".cache":       {},
	".idea":        {},
	".vscode":      {},
}

// WalkOptions configures repository traversal.
type WalkOptions struct {
	MaxFileSizeBytes int64
	BufferSize       int
}

// WalkedFile represents a discovered, supported, non-binary source file.
type WalkedFile struct {
	AbsPath  string
	RelPath  string // forward-slash relative path from repo root
	Language LanguageSpec
	Size     int64
}

// IgnoreMatcher evaluates .gitignore rules loaded from a repository root and looks into  subdirectories for nested gitignores using a method LoadDir.
type IgnoreMatcher struct {
	root  string
	rules []ignoreRule
}

type ignoreRule struct {
	baseDir  string // forward-slash dir relative to root ("" for root)
	pattern  string
	negated  bool
	dirOnly  bool
	anchored bool
}

// LoadIgnoreMatcher loads root .gitignore rules for the given workspace root.
func LoadIgnoreMatcher(root string) *IgnoreMatcher {
	m := &IgnoreMatcher{root: filepath.Clean(root)}
	m.LoadDir(root)
	return m
}

// LoadDir reads a .gitignore file inside absDir if present and appends its rules.
// Below is the method for the IgnoreMatdcher struct.
func (m *IgnoreMatcher) LoadDir(absDir string) {
	giPath := filepath.Join(absDir, ".gitignore")
	f, err := os.Open(giPath)
	if err != nil {
		return
	}
	defer f.Close()

	relDir, err := filepath.Rel(m.root, absDir)
	if err != nil || relDir == "." {
		relDir = ""
	} else {
		relDir = filepath.ToSlash(relDir)
	}

	scanner := bufio.NewScanner(f)
	for scanner.Scan() {
		line := strings.TrimRight(scanner.Text(), "\r\n")
		trimmed := strings.TrimSpace(line)
		if trimmed == "" || strings.HasPrefix(trimmed, "#") {
			continue
		}
		rule := parseIgnoreRule(relDir, trimmed)
		if rule.pattern != "" {
			m.rules = append(m.rules, rule)
		}
	}
}

func parseIgnoreRule(baseDir, raw string) ignoreRule {
	r := ignoreRule{baseDir: baseDir}
	if strings.HasPrefix(raw, "!") {
		r.negated = true
		raw = raw[1:]
	}
	if strings.HasSuffix(raw, "/") {
		r.dirOnly = true
		raw = strings.TrimSuffix(raw, "/")
	}
	if strings.HasPrefix(raw, "/") {
		r.anchored = true
		raw = strings.TrimPrefix(raw, "/")
	} else if strings.Contains(raw, "/") {
		r.anchored = true
	}
	r.pattern = raw
	return r
}

// IsIgnored reports whether a forward-slash relative path (or any parent directory) should be skipped.
func (m *IgnoreMatcher) IsIgnored(relPath string, isDir bool) bool {
	relPath = filepath.ToSlash(strings.TrimPrefix(relPath, "./"))
	for i := 0; i < len(relPath); i++ {
		if relPath[i] == '/' && m.isIgnoredSingle(relPath[:i], true) {
			return true
		}
	}
	return m.isIgnoredSingle(relPath, isDir)
}

func (m *IgnoreMatcher) isIgnoredSingle(relPath string, isDir bool) bool {
	base := path.Base(relPath)
	if isDir {
		if _, skip := defaultSkipDirs[base]; skip {
			return true
		}
	}
	if m == nil {
		return false
	}

	ignored := false
	for _, r := range m.rules {
		if r.dirOnly && !isDir {
			continue
		}
		target := relPath
		if r.baseDir != "" {
			prefix := r.baseDir + "/"
			if !strings.HasPrefix(relPath, prefix) {
				continue
			}
			target = strings.TrimPrefix(relPath, prefix)
		}
		if matchGitignorePattern(r.pattern, target, r.anchored) {
			ignored = !r.negated
		}
	}
	return ignored
}

func matchGitignorePattern(pattern, target string, anchored bool) bool {
	if !anchored {
		// Unanchored patterns match the basename or any trailing path segment.
		if ok, _ := path.Match(pattern, path.Base(target)); ok {
			return true
		}
		if strings.Contains(pattern, "**") {
			return matchDoublestar(pattern, target)
		}
		return false
	}
	if strings.Contains(pattern, "**") {
		return matchDoublestar(pattern, target)
	}
	ok, _ := path.Match(pattern, target)
	return ok
}

// matchDoublestar supports patterns containing "**" (e.g., "**/gen/*.go", "a/**/b").
func matchDoublestar(pattern, target string) bool {
	patSegs := strings.Split(pattern, "/")
	tgtSegs := strings.Split(target, "/")
	return matchSegs(patSegs, tgtSegs)
}

func matchSegs(pat, tgt []string) bool {
	for len(pat) > 0 {
		if pat[0] == "**" {
			// Skip consecutive ** segments.
			for len(pat) > 1 && pat[1] == "**" {
				pat = pat[1:]
			}
			if len(pat) == 1 {
				return true
			}
			for i := 0; i <= len(tgt); i++ {
				if matchSegs(pat[1:], tgt[i:]) {
					return true
				}
			}
			return false
		}
		if len(tgt) == 0 {
			return false
		}
		ok, _ := path.Match(pat[0], tgt[0])
		if !ok {
			return false
		}
		pat = pat[1:]
		tgt = tgt[1:]
	}
	return len(tgt) == 0
}

// IsBinaryFile sniffs the first 512 bytes for null bytes to skip binary assets.
func IsBinaryFile(absPath string) (bool, error) {
	f, err := os.Open(absPath)
	if err != nil {
		return false, err
	}
	defer f.Close()

	var buf [512]byte
	n, err := f.Read(buf[:])
	if err != nil && err != io.EOF {
		return false, err
	}
	return bytes.IndexByte(buf[:n], 0) >= 0, nil
}

// Walk streams supported, non-ignored, non-binary source files under root into a bounded channel.
func Walk(ctx context.Context, root string, opts WalkOptions) (<-chan WalkedFile, <-chan error) {
	maxSize := opts.MaxFileSizeBytes
	if maxSize <= 0 {
		maxSize = DefaultMaxFileSizeBytes
	}
	bufSize := opts.BufferSize
	if bufSize <= 0 {
		bufSize = DefaultWalkBufferSize
	}

	filesCh := make(chan WalkedFile, bufSize)
	errCh := make(chan error, 1)

	go func() {
		defer close(filesCh)
		defer close(errCh)

		cleanRoot, err := filepath.Abs(root)
		if err != nil {
			errCh <- err
			return
		}
		matcher := LoadIgnoreMatcher(cleanRoot)

		walkErr := filepath.WalkDir(cleanRoot, func(p string, d fs.DirEntry, err error) error {
			if err != nil {
				return nil // skip unreadable entries gracefully
			}
			select {
			case <-ctx.Done():
				return ctx.Err()
			default:
			}

			if p == cleanRoot {
				return nil
			}

			rel, relErr := filepath.Rel(cleanRoot, p)
			if relErr != nil {
				return nil
			}
			relSlash := filepath.ToSlash(rel)

			if d.IsDir() {
				if matcher.IsIgnored(relSlash, true) {
					return filepath.SkipDir
				}
				matcher.LoadDir(p)
				return nil
			}

			if matcher.IsIgnored(relSlash, false) {
				return nil
			}

			spec, ok := LanguageForFile(p)
			if !ok {
				return nil
			}

			info, statErr := d.Info()
			if statErr != nil || !info.Mode().IsRegular() {
				return nil
			}
			if info.Size() == 0 || info.Size() > maxSize {
				return nil
			}

			isBin, binErr := IsBinaryFile(p)
			if binErr != nil || isBin {
				return nil
			}

			wf := WalkedFile{
				AbsPath:  p,
				RelPath:  relSlash,
				Language: spec,
				Size:     info.Size(),
			}

			select {
			case filesCh <- wf:
				return nil
			case <-ctx.Done():
				return ctx.Err()
			}
		})

		if walkErr != nil && walkErr != context.Canceled {
			errCh <- walkErr
		}
	}()

	return filesCh, errCh
}

// WalkAll collects all walked files into a slice.
func WalkAll(ctx context.Context, root string, opts WalkOptions) ([]WalkedFile, error) {
	filesCh, errCh := Walk(ctx, root, opts)
	var out []WalkedFile
	for f := range filesCh {
		out = append(out, f)
	}
	if err := <-errCh; err != nil {
		return nil, err
	}
	return out, nil
}
