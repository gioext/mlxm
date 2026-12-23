package cache

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"
)

const modelDirPrefix = "models--"

// Model represents a cached Hugging Face model directory.
type Model struct {
	Index   int
	ID      string
	DirName string
	Path    string
	Size    int64
	ModTime time.Time
}

// Quantization describes quantization metadata from config.json.
type Quantization struct {
	Bits      int    `json:"bits"`
	GroupSize int    `json:"group_size"`
	Mode      string `json:"mode"`
}

// ModelDetail holds extended metadata for the info command.
type ModelDetail struct {
	Model
	Snapshots     []string
	ModelType     string
	Architectures []string
	DType         string
	Quantization  *Quantization
}

type modelConfig struct {
	ModelType          string        `json:"model_type"`
	Architectures      []string      `json:"architectures"`
	DType              string        `json:"dtype"`
	TorchDType         string        `json:"torch_dtype"`
	Quantization       *Quantization `json:"quantization"`
	QuantizationConfig *Quantization `json:"quantization_config"`
}

// HubCacheDir resolves the Hugging Face Hub cache directory following HF precedence:
// HF_HUB_CACHE -> HF_HOME/hub -> ~/.cache/huggingface/hub.
func HubCacheDir() (string, error) {
	if v := strings.TrimSpace(os.Getenv("HF_HUB_CACHE")); v != "" {
		return v, nil
	}
	if v := strings.TrimSpace(os.Getenv("HF_HOME")); v != "" {
		return filepath.Join(v, "hub"), nil
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return "", fmt.Errorf("failed to resolve home directory: %w", err)
	}
	return filepath.Join(home, ".cache", "huggingface", "hub"), nil
}

// List scans the Hugging Face Hub cache directory and returns cached models
// sorted deterministically by model ID with 1-based indices.
func List(cacheDir string) ([]Model, error) {
	entries, err := os.ReadDir(cacheDir)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, nil
		}
		return nil, fmt.Errorf("failed to read cache directory %s: %w", cacheDir, err)
	}

	var models []Model
	for _, entry := range entries {
		if !entry.IsDir() || !strings.HasPrefix(entry.Name(), modelDirPrefix) {
			continue
		}
		fullPath := filepath.Join(cacheDir, entry.Name())
		size, modTime, err := dirStats(fullPath)
		if err != nil {
			return nil, fmt.Errorf("failed to inspect %s: %w", fullPath, err)
		}
		models = append(models, Model{
			ID:      dirNameToModelID(entry.Name()),
			DirName: entry.Name(),
			Path:    fullPath,
			Size:    size,
			ModTime: modTime,
		})
	}

	sort.Slice(models, func(i, j int) bool {
		li, lj := strings.ToLower(models[i].ID), strings.ToLower(models[j].ID)
		if li != lj {
			return li < lj
		}
		return models[i].ID < models[j].ID
	})

	for i := range models {
		models[i].Index = i + 1
	}
	return models, nil
}

// ResolveCached resolves a 1-based index or model name against cached models.
func ResolveCached(cacheDir, target string) (Model, error) {
	target = strings.TrimSpace(target)
	if target == "" {
		return Model{}, errors.New("model target is required")
	}

	models, err := List(cacheDir)
	if err != nil {
		return Model{}, err
	}
	if len(models) == 0 {
		return Model{}, fmt.Errorf("no cached models found in %s", cacheDir)
	}

	if idx, err := strconv.Atoi(target); err == nil {
		if idx < 1 || idx > len(models) {
			return Model{}, fmt.Errorf("model index %d is out of range (1-%d)", idx, len(models))
		}
		return models[idx-1], nil
	}

	normalized := target
	if strings.HasPrefix(normalized, modelDirPrefix) {
		normalized = dirNameToModelID(normalized)
	}

	for _, m := range models {
		if m.ID == normalized {
			return m, nil
		}
	}
	for _, m := range models {
		if strings.EqualFold(m.ID, normalized) {
			return m, nil
		}
	}

	return Model{}, fmt.Errorf("cached model %q not found", target)
}

// ResolveModelID resolves a 1-based index to a cached model ID, or returns the
// provided model ID directly when a non-numeric identifier is given.
func ResolveModelID(cacheDir, target string) (string, error) {
	target = strings.TrimSpace(target)
	if target == "" {
		return "", errors.New("model target is required")
	}

	if idx, err := strconv.Atoi(target); err == nil {
		m, err := ResolveCached(cacheDir, strconv.Itoa(idx))
		if err != nil {
			return "", err
		}
		return m.ID, nil
	}

	if m, err := ResolveCached(cacheDir, target); err == nil {
		return m.ID, nil
	}
	return target, nil
}

// Inspect reads snapshot and config.json metadata for a cached model.
func Inspect(m Model) (ModelDetail, error) {
	detail := ModelDetail{Model: m}

	snapshotsDir := filepath.Join(m.Path, "snapshots")
	entries, err := os.ReadDir(snapshotsDir)
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return detail, fmt.Errorf("failed to read snapshots: %w", err)
	}

	var snapshots []string
	for _, e := range entries {
		if e.IsDir() {
			snapshots = append(snapshots, e.Name())
		}
	}
	sort.Strings(snapshots)
	detail.Snapshots = snapshots

	for _, snap := range snapshots {
		cfgPath := filepath.Join(snapshotsDir, snap, "config.json")
		data, err := os.ReadFile(cfgPath)
		if err != nil {
			continue
		}
		var cfg modelConfig
		if err := json.Unmarshal(data, &cfg); err != nil {
			continue
		}
		detail.ModelType = cfg.ModelType
		detail.Architectures = cfg.Architectures
		if cfg.DType != "" {
			detail.DType = cfg.DType
		} else {
			detail.DType = cfg.TorchDType
		}
		if cfg.Quantization != nil {
			detail.Quantization = cfg.Quantization
		} else if cfg.QuantizationConfig != nil {
			detail.Quantization = cfg.QuantizationConfig
		}
		break
	}

	return detail, nil
}

// Delete removes the cached model directory, its lock directory, and any shared
// hub/blobs files that are no longer referenced by other cached repositories.
func Delete(cacheDir string, m Model) error {
	sharedBlobs := collectSharedBlobs(cacheDir, m.Path)

	if err := os.RemoveAll(m.Path); err != nil {
		return fmt.Errorf("failed to delete %s: %w", m.Path, err)
	}
	lockPath := filepath.Join(cacheDir, ".locks", m.DirName)
	if err := os.RemoveAll(lockPath); err != nil {
		return fmt.Errorf("failed to delete lock directory %s: %w", lockPath, err)
	}

	if len(sharedBlobs) > 0 {
		referenced := collectAllReferencedSharedBlobs(cacheDir)
		for blobPath := range sharedBlobs {
			if _, stillUsed := referenced[blobPath]; stillUsed {
				continue
			}
			if err := os.Remove(blobPath); err != nil && !errors.Is(err, os.ErrNotExist) {
				return fmt.Errorf("failed to delete shared blob %s: %w", blobPath, err)
			}
			// Remove the shard directory (e.g. hub/blobs/92) if it became empty.
			_ = os.Remove(filepath.Dir(blobPath))
		}
	}
	return nil
}

// FormatSize formats a byte count into a human-readable string.
func FormatSize(bytes int64) string {
	const unit = 1024
	if bytes < unit {
		return fmt.Sprintf("%d B", bytes)
	}
	div, exp := int64(unit), 0
	for n := bytes / unit; n >= unit && exp < 3; n /= unit {
		div *= unit
		exp++
	}
	units := []string{"KB", "MB", "GB", "TB"}
	return fmt.Sprintf("%.1f %s", float64(bytes)/float64(div), units[exp])
}

func dirNameToModelID(dirName string) string {
	trimmed := strings.TrimPrefix(dirName, modelDirPrefix)
	return strings.ReplaceAll(trimmed, "--", "/")
}

func dirStats(root string) (int64, time.Time, error) {
	var total int64
	var latest time.Time
	seen := make(map[string]struct{})

	err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.Type()&os.ModeSymlink != 0 {
			resolved, err := filepath.EvalSymlinks(path)
			if err != nil {
				return nil
			}
			info, err := os.Stat(resolved)
			if err != nil || info.IsDir() {
				return nil
			}
			if info.ModTime().After(latest) {
				latest = info.ModTime()
			}
			if _, ok := seen[resolved]; !ok {
				seen[resolved] = struct{}{}
				total += info.Size()
			}
			return nil
		}

		info, err := d.Info()
		if err != nil {
			return err
		}
		if info.ModTime().After(latest) {
			latest = info.ModTime()
		}
		if !d.IsDir() {
			resolved, err := filepath.EvalSymlinks(path)
			if err != nil {
				resolved = path
			}
			if _, ok := seen[resolved]; !ok {
				seen[resolved] = struct{}{}
				total += info.Size()
			}
		}
		return nil
	})
	return total, latest, err
}

func collectSharedBlobs(cacheDir, repoDir string) map[string]struct{} {
	result := make(map[string]struct{})
	sharedRoot := filepath.Join(cacheDir, "blobs")
	if evalRoot, err := filepath.EvalSymlinks(sharedRoot); err == nil {
		sharedRoot = evalRoot
	}
	sharedPrefix := sharedRoot + string(filepath.Separator)

	_ = filepath.WalkDir(repoDir, func(path string, d fs.DirEntry, err error) error {
		if err != nil || d.Type()&os.ModeSymlink == 0 {
			return nil
		}
		resolved, err := filepath.EvalSymlinks(path)
		if err != nil {
			return nil
		}
		if strings.HasPrefix(resolved, sharedPrefix) {
			result[resolved] = struct{}{}
		}
		return nil
	})
	return result
}

func collectAllReferencedSharedBlobs(cacheDir string) map[string]struct{} {
	referenced := make(map[string]struct{})
	entries, err := os.ReadDir(cacheDir)
	if err != nil {
		return referenced
	}
	for _, entry := range entries {
		if !entry.IsDir() {
			continue
		}
		name := entry.Name()
		if name == "blobs" || name == ".locks" {
			continue
		}
		for p := range collectSharedBlobs(cacheDir, filepath.Join(cacheDir, name)) {
			referenced[p] = struct{}{}
		}
	}
	return referenced
}
