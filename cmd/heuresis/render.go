package main

import (
	"fmt"
	"io"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/model"
)

const titleBanner = ` ....    ....  ............ ....     .... ...........   ............   .........   ...   .........  
 ....    ....  ............ ....     .... ............. ............ .....  .....  .... ..... ..... 
 ....    ....  ....         ....     .... ....     .... ....         .....         .... ....        
 ............  ...........  ....     .... ............  ...........   ..........   ....  .......... 
 ....    ....  ....         ....     .... ...........   ....                .....  ....        .....
 ....    ....  ....         .....   ..... ....   .....  ....         ....    ....  .... ...     ....
 ....    ....  ............  ..........   ....     .... ............  ..........   .... ........... `

var colorEnabled = false

func initColor(noColorFlag bool) {
	if noColorFlag || os.Getenv("NO_COLOR") != "" || !isTerminal(os.Stdout) {
		colorEnabled = false
		return
	}
	colorEnabled = true
}

func isTerminal(f *os.File) bool {
	info, err := f.Stat()
	if err != nil {
		return false
	}
	return (info.Mode() & os.ModeCharDevice) != 0
}

func paint(code, text string) string {
	if !colorEnabled {
		return text
	}
	return "\033[" + code + "m" + text + "\033[0m"
}

func styleCyan(s string) string    { return paint("1;36", s) }
func styleGreen(s string) string   { return paint("1;32", s) }
func styleYellow(s string) string  { return paint("1;33", s) }
func styleRed(s string) string     { return paint("1;31", s) }
func styleMagenta(s string) string { return paint("1;35", s) }
func styleBold(s string) string    { return paint("1", s) }
func styleDim(s string) string     { return paint("2", s) }

func dimLabel(label string, width int) string {
	return styleDim(fmt.Sprintf("%-*s", width, label))
}

func renderBanner() string {
	return styleCyan(titleBanner) + "\n"
}

var spinnerFrames = []string{"⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"}

type progressRenderer struct {
	mu        sync.Mutex
	w         io.Writer
	isTTY     bool
	stage     string
	done      int
	total     int
	spinIdx   int
	startedAt time.Time
	active    bool
	stopCh    chan struct{}
	doneCh    chan struct{}
}

func newProgressRenderer(w io.Writer) *progressRenderer {
	tty := false
	if f, ok := w.(*os.File); ok {
		tty = isTerminal(f)
	}
	return &progressRenderer{w: w, isTTY: tty, startedAt: time.Now()}
}

func (p *progressRenderer) startTickerLocked() {
	if p.stopCh != nil {
		return
	}
	p.stopCh = make(chan struct{})
	p.doneCh = make(chan struct{})
	go func(stopCh, doneCh chan struct{}) {
		defer close(doneCh)
		ticker := time.NewTicker(120 * time.Millisecond)
		defer ticker.Stop()
		for {
			select {
			case <-stopCh:
				return
			case <-ticker.C:
				p.mu.Lock()
				if p.active {
					p.spinIdx = (p.spinIdx + 1) % len(spinnerFrames)
					p.drawLocked()
				}
				p.mu.Unlock()
			}
		}
	}(p.stopCh, p.doneCh)
}

func (p *progressRenderer) Update(stage string, done, total int) {
	if !p.isTTY {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()

	if p.stage != "" && p.stage != stage {
		fmt.Fprintln(p.w)
	}
	p.stage = stage
	p.done = done
	p.total = total
	p.active = true
	p.startTickerLocked()
	p.drawLocked()
}

func (p *progressRenderer) drawLocked() {
	spin := styleCyan(spinnerFrames[p.spinIdx])
	elapsed := styleDim(fmt.Sprintf("%.1fs", time.Since(p.startedAt).Seconds()))

	switch p.stage {
	case "parse":
		fmt.Fprintf(p.w, "\r  %s %s %d files · %d chunks  %s   ", spin, styleDim("Parsing AST..."), p.done, p.total, elapsed)
	case "embed":
		bar := renderBar(p.done, p.total, 24)
		pct := 0
		if p.total > 0 {
			pct = (p.done * 100) / p.total
		}
		fmt.Fprintf(p.w, "\r  %s %s %s %3d%%  %d/%d chunks  %s   ", spin, styleDim("Embedding"), bar, pct, p.done, p.total, elapsed)
	case "build":
		fmt.Fprintf(p.w, "\r  %s %s %d chunks...  %s   ", spin, styleDim("Building BM25 + HNSW"), p.total, elapsed)
	}
}

func (p *progressRenderer) Finish() {
	if !p.isTTY {
		return
	}
	p.mu.Lock()
	stopCh := p.stopCh
	doneCh := p.doneCh
	p.stopCh = nil
	p.doneCh = nil
	wasActive := p.active
	p.active = false
	p.mu.Unlock()

	if stopCh != nil {
		close(stopCh)
		<-doneCh
	}
	if wasActive {
		fmt.Fprintln(p.w)
	}
}

func renderBar(done, total, width int) string {
	filled := 0
	if total > 0 {
		filled = (done * width) / total
		if filled > width {
			filled = width
		}
	}
	return "[" + styleGreen(strings.Repeat("█", filled)) + styleDim(strings.Repeat("░", width-filled)) + "]"
}

func printSearchResults(w io.Writer, results []model.SearchResult, mode model.SearchMode, elapsed time.Duration, maxLines int) {
	if maxLines <= 0 {
		maxLines = 12
	}
	modeBadge := styleGreen(string(mode))
	if mode == model.ModeLexical {
		modeBadge = styleYellow(string(mode))
	}

	fmt.Fprintf(w, "\n%s · mode: %s · %s\n",
		styleBold(fmt.Sprintf("%d results", len(results))),
		modeBadge,
		styleDim(elapsed.Round(100*time.Microsecond).String()),
	)
	if len(results) == 0 {
		fmt.Fprintln(w, styleDim("  No matching code chunks found."))
		return
	}

	for i, r := range results {
		ch := r.Chunk
		rank := styleYellow(fmt.Sprintf("#%d", i+1))
		loc := styleCyan(fmt.Sprintf("%s:%d-%d", ch.FilePath, ch.StartLine, ch.EndLine))
		sym := styleBold(ch.SymbolName)
		kind := styleMagenta(fmt.Sprintf("[%s]", ch.SymbolKind))

		fmt.Fprintf(w, "\n%s  %s  %s  %s\n", rank, loc, sym, kind)
		fmt.Fprintf(w, "    %s\n", styleDim(fmt.Sprintf("RRF %.4f  ·  BM25 %.2f  ·  Vector %.2f", r.RRFScore, r.BM25Score, r.VectorScore)))

		lines := strings.Split(strings.TrimRight(ch.Code, "\r\n"), "\n")
		limit := len(lines)
		if limit > maxLines {
			limit = maxLines
		}
		for idx := 0; idx < limit; idx++ {
			lineNum := ch.StartLine + idx
			text := strings.TrimRight(lines[idx], "\r")
			fmt.Fprintf(w, "    %s %s\n", styleDim(fmt.Sprintf("%4d │", lineNum)), text)
		}
		if len(lines) > maxLines {
			fmt.Fprintf(w, "    %s\n", styleDim(fmt.Sprintf("... (%d more lines)", len(lines)-maxLines)))
		}
	}
	fmt.Fprintln(w)
}

func printStatsTable(w io.Writer, st model.IndexStats) {
	modeText := styleGreen(string(st.ActiveMode))
	if st.ActiveMode == model.ModeLexical {
		modeText = styleYellow(string(st.ActiveMode))
	}

	tombPct := 0.0
	if st.TotalChunks > 0 {
		tombPct = float64(st.Tombstones) * 100 / float64(st.TotalChunks)
	}
	syncText := "never"
	if !st.LastSyncTime.IsZero() {
		syncText = st.LastSyncTime.Format("2006-01-02 15:04:05 (-07:00)")
	}
	embedInfo := st.EmbeddingModel
	if st.EmbeddingDim > 0 {
		embedInfo = fmt.Sprintf("%s (%dd)", st.EmbeddingModel, st.EmbeddingDim)
	}

	fmt.Fprintf(w, "\n%s\n%s\n", styleBold("Heuresis Index Stats"), styleDim("────────────────────"))
	rows := [][2]string{
		{"Workspace", st.WorkspacePath},
		{"Active Mode", modeText},
		{"Embedding", embedInfo},
		{"Files", fmt.Sprintf("%d", st.TotalFiles)},
		{"Active Chunks", fmt.Sprintf("%d", st.ActiveChunks)},
		{"Tombstones", fmt.Sprintf("%d (%.1f%%)", st.Tombstones, tombPct)},
		{"Vectors", fmt.Sprintf("%d", st.VectorCount)},
		{"Index Size", fmt.Sprintf("%s (.heuresis/index.bin)", formatBytes(st.IndexSizeBytes))},
		{"Last Sync", syncText},
	}
	for _, row := range rows {
		fmt.Fprintf(w, "  %s %s\n", dimLabel(row[0], 15), row[1])
	}
	fmt.Fprintln(w)
}

func formatBytes(n int64) string {
	switch {
	case n >= 1<<20:
		return fmt.Sprintf("%.2f MB", float64(n)/(1<<20))
	case n >= 1<<10:
		return fmt.Sprintf("%.1f KB", float64(n)/(1<<10))
	default:
		return fmt.Sprintf("%d B", n)
	}
}
