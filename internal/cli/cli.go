package cli

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"syscall"
	"text/tabwriter"

	"mlxm/internal/cache"
	"mlxm/internal/client"
	"mlxm/internal/runner"
	"mlxm/internal/server"
)

// Version is overridden at build time via -ldflags if needed.
var Version = "dev"

const defaultMaxTokens = 4096

// Run executes the mlxm CLI with the given arguments (excluding argv[0]).
func Run(args []string, stdin io.Reader, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		printUsage(stdout)
		return 0
	}

	cmd := args[0]
	rest := args[1:]

	var err error
	switch cmd {
	case "list", "ls":
		err = runList(stdout)
	case "info":
		err = runInfo(rest, stdout)
	case "pull":
		err = runPull(rest)
	case "delete", "rm":
		err = runDelete(rest, stdin, stdout)
	case "serve":
		err = runServe(rest, stdout)
	case "status":
		err = runStatus(stdout)
	case "stop":
		err = runStop(stdout)
	case "ask":
		err = runAsk(rest, stdin, stdout)
	case "install":
		err = runInstall(stdout)
	case "upgrade":
		err = runUpgrade(stdout)
	case "version", "-v", "--version":
		err = runVersion(stdout)
	case "help", "-h", "--help":
		printUsage(stdout)
		return 0
	default:
		fmt.Fprintf(stderr, "unknown command: %s\n\n", cmd)
		printUsage(stderr)
		return 1
	}

	if err != nil {
		fmt.Fprintf(stderr, "error: %v\n", err)
		return 1
	}
	return 0
}

func runList(stdout io.Writer) error {
	cacheDir, err := cache.HubCacheDir()
	if err != nil {
		return err
	}

	models, err := cache.List(cacheDir)
	if err != nil {
		return err
	}
	if len(models) == 0 {
		fmt.Fprintf(stdout, "No cached models found (%s)\n", cacheDir)
		return nil
	}

	tw := tabwriter.NewWriter(stdout, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "#\tMODEL\tSIZE\tMODIFIED")
	for _, m := range models {
		fmt.Fprintf(tw, "%d\t%s\t%s\t%s\n",
			m.Index,
			m.ID,
			cache.FormatSize(m.Size),
			m.ModTime.Format("2006-01-02 15:04"),
		)
	}
	return tw.Flush()
}

func runInfo(args []string, stdout io.Writer) error {
	if len(args) == 0 {
		return errors.New("usage: mlxm info <index|model>")
	}
	cacheDir, err := cache.HubCacheDir()
	if err != nil {
		return err
	}

	m, err := cache.ResolveCached(cacheDir, args[0])
	if err != nil {
		return err
	}
	detail, err := cache.Inspect(m)
	if err != nil {
		return err
	}

	fmt.Fprintf(stdout, "Index:         %d\n", detail.Index)
	fmt.Fprintf(stdout, "Model:         %s\n", detail.ID)
	fmt.Fprintf(stdout, "Size:          %s\n", cache.FormatSize(detail.Size))
	fmt.Fprintf(stdout, "Modified:      %s\n", detail.ModTime.Format("2006-01-02 15:04:05"))
	fmt.Fprintf(stdout, "Path:          %s\n", detail.Path)
	if len(detail.Snapshots) > 0 {
		fmt.Fprintf(stdout, "Snapshots:     %s\n", strings.Join(detail.Snapshots, ", "))
	}
	if detail.ModelType != "" {
		fmt.Fprintf(stdout, "Model Type:    %s\n", detail.ModelType)
	}
	if len(detail.Architectures) > 0 {
		fmt.Fprintf(stdout, "Architectures: %s\n", strings.Join(detail.Architectures, ", "))
	}
	if detail.DType != "" {
		fmt.Fprintf(stdout, "DType:         %s\n", detail.DType)
	}
	if detail.Quantization != nil && detail.Quantization.Bits > 0 {
		var parts []string
		parts = append(parts, fmt.Sprintf("%d-bit", detail.Quantization.Bits))
		if detail.Quantization.GroupSize > 0 {
			parts = append(parts, fmt.Sprintf("group_size=%d", detail.Quantization.GroupSize))
		}
		if detail.Quantization.Mode != "" {
			parts = append(parts, fmt.Sprintf("mode=%s", detail.Quantization.Mode))
		}
		fmt.Fprintf(stdout, "Quantization:  %s\n", strings.Join(parts, ", "))
	}
	return nil
}

func runPull(args []string) error {
	if len(args) == 0 {
		return errors.New("usage: mlxm pull <model> [hf download options...]")
	}
	hfBin, err := runner.FindHF()
	if err != nil {
		return err
	}
	cmdArgs := append([]string{"download"}, stripLeadingDoubleDash(args)...)
	return runner.RunAttached(hfBin, cmdArgs...)
}

func runDelete(args []string, stdin io.Reader, stdout io.Writer) error {
	var target string
	var yes bool

	for _, arg := range args {
		switch arg {
		case "-y", "--yes":
			yes = true
		default:
			if strings.HasPrefix(arg, "-") {
				return fmt.Errorf("unknown option: %s", arg)
			}
			if target != "" {
				return errors.New("usage: mlxm delete <index|model> [-y|--yes]")
			}
			target = arg
		}
	}
	if target == "" {
		return errors.New("usage: mlxm delete <index|model> [-y|--yes]")
	}

	cacheDir, err := cache.HubCacheDir()
	if err != nil {
		return err
	}
	m, err := cache.ResolveCached(cacheDir, target)
	if err != nil {
		return err
	}

	if !yes {
		fmt.Fprintf(stdout, "Target: %s (%s)\n", m.ID, cache.FormatSize(m.Size))
		fmt.Fprint(stdout, "Delete this cached model? [y/N]: ")
		reader := bufio.NewReader(stdin)
		line, err := reader.ReadString('\n')
		if err != nil && !errors.Is(err, io.EOF) {
			return fmt.Errorf("failed to read confirmation input: %w", err)
		}
		ans := strings.ToLower(strings.TrimSpace(line))
		if ans != "y" && ans != "yes" {
			fmt.Fprintln(stdout, "Cancelled.")
			return nil
		}
	}

	if err := cache.Delete(cacheDir, m); err != nil {
		return err
	}
	fmt.Fprintf(stdout, "Deleted: %s (%s)\n", m.ID, cache.FormatSize(m.Size))
	return nil
}

func runServe(args []string, stdout io.Writer) error {
	if len(args) == 0 {
		return errors.New("usage: mlxm serve <index|model> [-d|--daemon] [mlx_lm server options...]")
	}

	var target string
	var daemon bool
	var extraArgs []string

	for i := 0; i < len(args); i++ {
		arg := args[i]
		if arg == "--" {
			extraArgs = append(extraArgs, args[i+1:]...)
			break
		}
		if arg == "-d" || arg == "--daemon" {
			daemon = true
			continue
		}
		if target == "" && !strings.HasPrefix(arg, "-") {
			target = arg
			continue
		}
		extraArgs = append(extraArgs, arg)
	}

	if target == "" {
		return errors.New("usage: mlxm serve <index|model> [-d|--daemon] [mlx_lm server options...]")
	}

	cacheDir, err := cache.HubCacheDir()
	if err != nil {
		return err
	}
	modelID, err := cache.ResolveModelID(cacheDir, target)
	if err != nil {
		return err
	}
	mlxBin, err := runner.FindMLXLm()
	if err != nil {
		return err
	}
	stateDir, err := server.StateDir()
	if err != nil {
		return err
	}

	extraArgs = withDefaultMaxTokens(extraArgs)

	if daemon {
		st, err := server.StartDaemon(stateDir, mlxBin, modelID, extraArgs)
		if err != nil {
			return err
		}
		fmt.Fprintf(stdout, "Server started in background.\n")
		fmt.Fprintf(stdout, "  Model: %s\n", st.Model)
		fmt.Fprintf(stdout, "  PID:   %d\n", st.PID)
		fmt.Fprintf(stdout, "  URL:   http://%s:%s\n", st.Host, st.Port)
		fmt.Fprintf(stdout, "  Log:   %s\n", st.LogPath)
		return nil
	}

	return server.StartForeground(stateDir, mlxBin, modelID, extraArgs)
}

func runStop(stdout io.Writer) error {
	stateDir, err := server.StateDir()
	if err != nil {
		return err
	}
	st, stopped, err := server.Stop(stateDir)
	if err != nil {
		return err
	}
	if !stopped {
		fmt.Fprintln(stdout, "No running server.")
		return nil
	}
	fmt.Fprintf(stdout, "Server stopped (PID: %d, model: %s)\n", st.PID, st.Model)
	return nil
}

func runStatus(stdout io.Writer) error {
	stateDir, err := server.StateDir()
	if err != nil {
		return err
	}
	st, running, err := server.Status(stateDir)
	if err != nil {
		return err
	}
	if !running {
		fmt.Fprintln(stdout, "Server is stopped.")
		return nil
	}

	mode := "foreground"
	if st.Daemon {
		mode = "daemon"
	}
	fmt.Fprintln(stdout, "Server is running.")
	fmt.Fprintf(stdout, "  Model:   %s\n", st.Model)
	fmt.Fprintf(stdout, "  PID:     %d\n", st.PID)
	fmt.Fprintf(stdout, "  URL:     http://%s:%s\n", st.Host, st.Port)
	fmt.Fprintf(stdout, "  Mode:    %s\n", mode)
	fmt.Fprintf(stdout, "  Started: %s\n", st.StartedAt.Format("2006-01-02 15:04:05"))
	if st.LogPath != "" {
		fmt.Fprintf(stdout, "  Log:     %s\n", st.LogPath)
	}
	return nil
}

func runAsk(args []string, stdin io.Reader, stdout io.Writer) error {
	opts := client.AskOptions{
		MaxTokens: defaultMaxTokens,
		IsTTY:     isTTYWriter(stdout),
	}
	var promptParts []string

	for i := 0; i < len(args); i++ {
		arg := args[i]
		switch {
		case arg == "--":
			promptParts = append(promptParts, args[i+1:]...)
			i = len(args)
		case arg == "--show-thinking":
			opts.ShowThinking = true
		case arg == "--url" && i+1 < len(args):
			opts.BaseURL = args[i+1]
			i++
		case strings.HasPrefix(arg, "--url="):
			opts.BaseURL = strings.TrimPrefix(arg, "--url=")
		case arg == "--model" && i+1 < len(args):
			opts.Model = args[i+1]
			i++
		case strings.HasPrefix(arg, "--model="):
			opts.Model = strings.TrimPrefix(arg, "--model=")
		case arg == "--system" && i+1 < len(args):
			opts.System = args[i+1]
			i++
		case strings.HasPrefix(arg, "--system="):
			opts.System = strings.TrimPrefix(arg, "--system=")
		case (arg == "--max-tokens" || arg == "-m") && i+1 < len(args):
			n, err := strconv.Atoi(args[i+1])
			if err != nil || n <= 0 {
				return fmt.Errorf("--max-tokens must be a positive integer: %s", args[i+1])
			}
			opts.MaxTokens = n
			i++
		case strings.HasPrefix(arg, "--max-tokens="):
			val := strings.TrimPrefix(arg, "--max-tokens=")
			n, err := strconv.Atoi(val)
			if err != nil || n <= 0 {
				return fmt.Errorf("--max-tokens must be a positive integer: %s", val)
			}
			opts.MaxTokens = n
		case arg == "--temp" && i+1 < len(args):
			v, err := strconv.ParseFloat(args[i+1], 64)
			if err != nil {
				return fmt.Errorf("--temp must be a number: %s", args[i+1])
			}
			opts.Temp = &v
			i++
		case strings.HasPrefix(arg, "--temp="):
			val := strings.TrimPrefix(arg, "--temp=")
			v, err := strconv.ParseFloat(val, 64)
			if err != nil {
				return fmt.Errorf("--temp must be a number: %s", val)
			}
			opts.Temp = &v
		case strings.HasPrefix(arg, "-"):
			return fmt.Errorf("unknown option: %s", arg)
		default:
			promptParts = append(promptParts, arg)
		}
	}

	if len(promptParts) > 0 {
		opts.Prompt = strings.Join(promptParts, " ")
	} else if isPipedStdin(stdin) {
		data, err := io.ReadAll(stdin)
		if err != nil {
			return fmt.Errorf("failed to read stdin: %w", err)
		}
		opts.Prompt = strings.TrimSpace(string(data))
	}

	if opts.Prompt == "" {
		return errors.New("prompt is required (e.g. mlxm ask \"Hello\")")
	}

	if opts.BaseURL == "" {
		stateDir, err := server.StateDir()
		if err != nil {
			return err
		}
		st, running, err := server.Status(stateDir)
		if err != nil {
			return err
		}
		if !running {
			return errors.New("no running server found; start one with `mlxm serve <index|model> -d` or pass `--url`")
		}
		host := st.Host
		if host == "0.0.0.0" || host == "" {
			host = "127.0.0.1"
		}
		opts.BaseURL = fmt.Sprintf("http://%s:%s", host, st.Port)
		if opts.Model == "" {
			opts.Model = st.Model
		}
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	return client.Ask(ctx, opts, stdout)
}

func runInstall(stdout io.Writer) error {
	uvBin, err := runner.FindUV()
	if err != nil {
		return err
	}
	fmt.Fprintln(stdout, "Running `uv tool install mlx-lm`...")
	if err := runner.RunAttached(uvBin, "tool", "install", "mlx-lm"); err != nil {
		return err
	}
	if v, err := runner.MLXLmVersion(); err == nil {
		fmt.Fprintf(stdout, "Installed mlx-lm %s.\n", v)
	}
	return nil
}

func runUpgrade(stdout io.Writer) error {
	uvBin, err := runner.FindUV()
	if err != nil {
		return err
	}
	before, beforeErr := runner.MLXLmVersion()
	if beforeErr == nil {
		fmt.Fprintf(stdout, "Current mlx-lm version: %s\n", before)
	}
	if err := runner.RunAttached(uvBin, "tool", "upgrade", "mlx-lm"); err != nil {
		return err
	}
	after, afterErr := runner.MLXLmVersion()
	if afterErr == nil {
		if beforeErr == nil && before == after {
			fmt.Fprintf(stdout, "mlx-lm is already up to date (%s).\n", after)
		} else {
			fmt.Fprintf(stdout, "Upgraded mlx-lm to %s.\n", after)
		}
	}
	return nil
}

func runVersion(stdout io.Writer) error {
	fmt.Fprintf(stdout, "mlxm:   %s\n", Version)
	if v, err := runner.MLXLmVersion(); err == nil {
		fmt.Fprintf(stdout, "mlx-lm: %s\n", v)
	} else {
		fmt.Fprintln(stdout, "mlx-lm: not installed")
	}
	return nil
}

func stripLeadingDoubleDash(args []string) []string {
	if len(args) > 0 && args[0] == "--" {
		return args[1:]
	}
	return args
}

func withDefaultMaxTokens(args []string) []string {
	for _, a := range args {
		if a == "--max-tokens" || strings.HasPrefix(a, "--max-tokens=") {
			return args
		}
	}
	out := make([]string, 0, len(args)+2)
	out = append(out, "--max-tokens", strconv.Itoa(defaultMaxTokens))
	out = append(out, args...)
	return out
}

func isPipedStdin(r io.Reader) bool {
	f, ok := r.(*os.File)
	if !ok {
		return true
	}
	info, err := f.Stat()
	if err != nil {
		return false
	}
	return info.Mode()&os.ModeCharDevice == 0
}

func isTTYWriter(w io.Writer) bool {
	f, ok := w.(*os.File)
	if !ok {
		return false
	}
	info, err := f.Stat()
	if err != nil {
		return false
	}
	return info.Mode()&os.ModeCharDevice != 0
}

func printUsage(w io.Writer) {
	fmt.Fprintln(w, `mlxm - lightweight CLI wrapper for mlx-lm

Usage:
  mlxm <command> [args...]

Model Management:
  list                              List cached models with index, size, and modified time
  info <index|model>                Show cached model details (path, size, quantization, etc.)
  pull <model> [options...]         Download a model from Hugging Face into cache
  delete <index|model> [-y|--yes]   Delete a model from cache

Server & Query:
  serve <index|model> [-d] [options...]  Start mlx_lm server (-d for background daemon)
  status                                 Show running server status
  stop                                   Stop the running server
  ask [prompt] [options...]              Query the running server (hides thinking as "Thinking...")
    --max-tokens, -m <int>  Maximum tokens to generate (default: 4096)
    --temp <float>          Sampling temperature
    --system <text>         System prompt
    --show-thinking         Show thinking/reasoning output as-is
    --url <url>             Override server base URL
    --model <model>         Override model name in request

Environment:
  install                           Install mlx-lm via uv tool
  upgrade                           Upgrade mlx-lm via uv tool
  version                           Show mlxm and mlx-lm versions`)
}
