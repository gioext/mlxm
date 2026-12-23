package cache_test

import (
	"os"
	"path/filepath"
	"testing"

	"mlxm/internal/cache"
)

func createTestModel(t *testing.T, cacheDir, org, repo string, blobBytes []byte, configJSON string) string {
	t.Helper()
	dirName := "models--" + org + "--" + repo
	modelDir := filepath.Join(cacheDir, dirName)
	blobsDir := filepath.Join(modelDir, "blobs")
	snapDir := filepath.Join(modelDir, "snapshots", "abc12345")
	lockDir := filepath.Join(cacheDir, ".locks", dirName)

	for _, d := range []string{blobsDir, snapDir, lockDir} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatalf("mkdir %s: %v", d, err)
		}
	}

	blobPath := filepath.Join(blobsDir, "weights-blob")
	if err := os.WriteFile(blobPath, blobBytes, 0o644); err != nil {
		t.Fatalf("write blob: %v", err)
	}
	if err := os.Symlink(blobPath, filepath.Join(snapDir, "model.safetensors")); err != nil {
		t.Fatalf("symlink blob: %v", err)
	}
	if configJSON != "" {
		cfgBlob := filepath.Join(blobsDir, "config-blob")
		if err := os.WriteFile(cfgBlob, []byte(configJSON), 0o644); err != nil {
			t.Fatalf("write config blob: %v", err)
		}
		if err := os.Symlink(cfgBlob, filepath.Join(snapDir, "config.json")); err != nil {
			t.Fatalf("symlink config: %v", err)
		}
	}
	if err := os.WriteFile(filepath.Join(lockDir, "weights.lock"), []byte("lock"), 0o644); err != nil {
		t.Fatalf("write lock: %v", err)
	}
	return modelDir
}

func TestCacheListResolveInspectDelete(t *testing.T) {
	cacheDir := t.TempDir()

	cfgA := `{"model_type":"qwen3","architectures":["Qwen3ForCausalLM"],"dtype":"bfloat16","quantization":{"bits":4,"group_size":64,"mode":"affine"}}`
	blobA := make([]byte, 2048)
	blobB := make([]byte, 1024)

	createTestModel(t, cacheDir, "mlx-community", "Qwen3-8B-4bit", blobA, cfgA)
	createTestModel(t, cacheDir, "alpha-org", "Alpha-Model-8bit", blobB, "")

	models, err := cache.List(cacheDir)
	if err != nil {
		t.Fatalf("List failed: %v", err)
	}
	if len(models) != 2 {
		t.Fatalf("expected 2 models, got %d", len(models))
	}

	// Sorted alphabetically by ID (case-insensitive)
	if models[0].Index != 1 || models[0].ID != "alpha-org/Alpha-Model-8bit" {
		t.Fatalf("unexpected model[0]: %+v", models[0])
	}
	if models[1].Index != 2 || models[1].ID != "mlx-community/Qwen3-8B-4bit" {
		t.Fatalf("unexpected model[1]: %+v", models[1])
	}

	// Symlinks in snapshots/ must not double-count blob bytes.
	if models[0].Size != int64(len(blobB)) {
		t.Fatalf("expected size %d for model[0], got %d", len(blobB), models[0].Size)
	}
	expectedSizeA := int64(len(blobA) + len(cfgA))
	if models[1].Size != expectedSizeA {
		t.Fatalf("expected size %d for model[1], got %d", expectedSizeA, models[1].Size)
	}

	// Resolve by index and by name
	resolved, err := cache.ResolveCached(cacheDir, "2")
	if err != nil || resolved.ID != "mlx-community/Qwen3-8B-4bit" {
		t.Fatalf("ResolveCached(2) = (%+v, %v)", resolved, err)
	}
	if _, err := cache.ResolveCached(cacheDir, "3"); err == nil {
		t.Fatal("expected out-of-range error for index 3")
	}

	// ResolveModelID passes through unknown non-numeric repo names
	id, err := cache.ResolveModelID(cacheDir, "some-org/remote-only-model")
	if err != nil || id != "some-org/remote-only-model" {
		t.Fatalf("ResolveModelID passthrough = (%q, %v)", id, err)
	}

	// Inspect reads quantization metadata from symlinked config.json
	detail, err := cache.Inspect(resolved)
	if err != nil {
		t.Fatalf("Inspect failed: %v", err)
	}
	if detail.ModelType != "qwen3" || detail.DType != "bfloat16" {
		t.Fatalf("unexpected detail: %+v", detail)
	}
	if detail.Quantization == nil || detail.Quantization.Bits != 4 || detail.Quantization.GroupSize != 64 || detail.Quantization.Mode != "affine" {
		t.Fatalf("unexpected quantization: %+v", detail.Quantization)
	}

	// Delete removes model dir and lock dir while leaving other models intact
	if err := cache.Delete(cacheDir, models[0]); err != nil {
		t.Fatalf("Delete failed: %v", err)
	}
	if _, err := os.Stat(models[0].Path); !os.IsNotExist(err) {
		t.Fatalf("expected deleted model dir to be gone, err=%v", err)
	}
	if _, err := os.Stat(filepath.Join(cacheDir, ".locks", models[0].DirName)); !os.IsNotExist(err) {
		t.Fatalf("expected deleted lock dir to be gone, err=%v", err)
	}

	remaining, err := cache.List(cacheDir)
	if err != nil || len(remaining) != 1 || remaining[0].ID != "mlx-community/Qwen3-8B-4bit" {
		t.Fatalf("unexpected remaining models: %+v, err=%v", remaining, err)
	}
}

func TestSharedHubBlobsSizeAndDelete(t *testing.T) {
	cacheDir := t.TempDir()

	// Create shared hub/blobs/<shard>/<hash> files (HF Hub 2.x layout)
	uniqueBlobDir := filepath.Join(cacheDir, "blobs", "aa")
	sharedBlobDir := filepath.Join(cacheDir, "blobs", "bb")
	for _, d := range []string{uniqueBlobDir, sharedBlobDir} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatalf("mkdir %s: %v", d, err)
		}
	}

	uniqueBlob := filepath.Join(uniqueBlobDir, "aa1111")
	sharedBlob := filepath.Join(sharedBlobDir, "bb2222")
	if err := os.WriteFile(uniqueBlob, make([]byte, 4096), 0o644); err != nil {
		t.Fatalf("write unique blob: %v", err)
	}
	if err := os.WriteFile(sharedBlob, make([]byte, 8192), 0o644); err != nil {
		t.Fatalf("write shared blob: %v", err)
	}

	// Model A references uniqueBlob + sharedBlob via 2-level symlinks (snapshots -> model blobs -> hub/blobs)
	setupLinkedModel := func(org, repo string, links map[string]string) {
		modelDir := filepath.Join(cacheDir, "models--"+org+"--"+repo)
		blobsDir := filepath.Join(modelDir, "blobs")
		snapDir := filepath.Join(modelDir, "snapshots", "rev1")
		for _, d := range []string{blobsDir, snapDir} {
			if err := os.MkdirAll(d, 0o755); err != nil {
				t.Fatalf("mkdir %s: %v", d, err)
			}
		}
		for name, target := range links {
			relToShared, err := filepath.Rel(blobsDir, target)
			if err != nil {
				t.Fatalf("rel path: %v", err)
			}
			modelBlobLink := filepath.Join(blobsDir, name)
			if err := os.Symlink(relToShared, modelBlobLink); err != nil {
				t.Fatalf("symlink model blob: %v", err)
			}
			if err := os.Symlink(filepath.Join("..", "..", "blobs", name), filepath.Join(snapDir, name+".safetensors")); err != nil {
				t.Fatalf("symlink snapshot: %v", err)
			}
		}
	}

	setupLinkedModel("org", "model-a", map[string]string{
		"hash-unique": uniqueBlob,
		"hash-shared": sharedBlob,
	})
	setupLinkedModel("org", "model-b", map[string]string{
		"hash-shared": sharedBlob,
	})

	models, err := cache.List(cacheDir)
	if err != nil || len(models) != 2 {
		t.Fatalf("List = (%+v, %v)", models, err)
	}
	// Model A must count uniqueBlob (4096) + sharedBlob (8192) once each = 12288
	if models[0].ID != "org/model-a" || models[0].Size != 4096+8192 {
		t.Fatalf("expected model-a size %d, got %+v", 4096+8192, models[0])
	}
	// Model B must count sharedBlob (8192) once
	if models[1].ID != "org/model-b" || models[1].Size != 8192 {
		t.Fatalf("expected model-b size %d, got %+v", 8192, models[1])
	}

	// Deleting model-a must remove uniqueBlob (unreferenced) but keep sharedBlob (still used by model-b)
	if err := cache.Delete(cacheDir, models[0]); err != nil {
		t.Fatalf("Delete model-a: %v", err)
	}
	if _, err := os.Stat(uniqueBlob); !os.IsNotExist(err) {
		t.Fatalf("expected unreferenced shared blob to be deleted, err=%v", err)
	}
	if _, err := os.Stat(sharedBlob); err != nil {
		t.Fatalf("expected still-referenced shared blob to remain, err=%v", err)
	}

	// Deleting model-b must now remove sharedBlob as well
	if err := cache.Delete(cacheDir, models[1]); err != nil {
		t.Fatalf("Delete model-b: %v", err)
	}
	if _, err := os.Stat(sharedBlob); !os.IsNotExist(err) {
		t.Fatalf("expected shared blob to be deleted after last reference removed, err=%v", err)
	}
}
