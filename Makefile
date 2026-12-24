# bihaba-serve Makefile — Created by Boy Barley (Bihaba — Team Pasai Aceh)
CXX        := clang++
CXXFLAGS   := -O3 -std=c++17 -fobjc-arc
FRAMEWORKS := -framework Metal -framework Foundation -framework ImageIO -framework CoreGraphics -framework Accelerate

BUILD_DIR  := build

.PHONY: all qwen35 kisi transformer supertonic inkling mage dbagah-bench clean install uninstall

all: qwen35 kisi transformer supertonic inkling mage

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

qwen35: $(BUILD_DIR)
	@echo "▸ Compiling bihaba-qwen35 (Qwen3.5 Dense & 256-Expert MoE)..."
	$(CXX) $(CXXFLAGS) engines/qwen35/main.mm $(FRAMEWORKS) -o $(BUILD_DIR)/bihaba-qwen35
	@cp engines/qwen35/kernels.metal $(BUILD_DIR)/qwen35_kernels.metal
	@cp engines/qwen35/vision.metal $(BUILD_DIR)/qwen35_vision.metal
	@cp engines/dbagah/draf.metal $(BUILD_DIR)/dbagah_draf.metal
	@echo "✓ Built $(BUILD_DIR)/bihaba-qwen35"

kisi: $(BUILD_DIR)
	@echo "▸ Compiling bihaba-kisi (Bihaba engine: KISI format; fork of qwen35)..."
	$(CXX) $(CXXFLAGS) engines/bihaba/main.mm $(FRAMEWORKS) -o $(BUILD_DIR)/bihaba-kisi
	@cp engines/bihaba/kernels.metal $(BUILD_DIR)/bihaba_kernels.metal
	@cp engines/bihaba/vision.metal $(BUILD_DIR)/bihaba_vision.metal
	@echo "✓ Built $(BUILD_DIR)/bihaba-kisi"

transformer: $(BUILD_DIR)
	@echo "▸ Compiling bihaba-transformer (Qwen2.5 / Qwen3 / Llama / MNN-Pocket)..."
	$(CXX) $(CXXFLAGS) engines/transformer/main.mm $(FRAMEWORKS) -o $(BUILD_DIR)/bihaba-transformer
	@cp engines/transformer/kernels.metal $(BUILD_DIR)/transformer_kernels.metal
	@cp engines/transformer/audio.metal $(BUILD_DIR)/transformer_audio.metal
	@cp engines/qwen35/vision.metal $(BUILD_DIR)/qwen35_vision.metal
	@echo "✓ Built $(BUILD_DIR)/bihaba-transformer"

inkling: $(BUILD_DIR)
	@echo "▸ Compiling bihaba-inkling (Inkling 2 Mini, looped MoE; stage 1)..."
	$(CXX) $(CXXFLAGS) engines/inkling/main.mm $(FRAMEWORKS) -o $(BUILD_DIR)/bihaba-inkling
	@cp engines/inkling/kernels.metal $(BUILD_DIR)/inkling_kernels.metal
	@echo "✓ Built $(BUILD_DIR)/bihaba-inkling"

mage: $(BUILD_DIR)
	@echo "▸ Compiling bihaba-mage (Mage-Flow image generation; stage 1: kernels)..."
	$(CXX) $(CXXFLAGS) engines/mage/main.mm $(FRAMEWORKS) -o $(BUILD_DIR)/bihaba-mage
	@cp engines/mage/kernels.metal $(BUILD_DIR)/mage_kernels.metal
	@echo "✓ Built $(BUILD_DIR)/bihaba-mage"

# Microbenchmark only (not part of `all`): draft-verification kernels against the ones bihaba-qwen35 runs today
dbagah-bench: $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) engines/dbagah/bench.mm $(FRAMEWORKS) -o $(BUILD_DIR)/bihaba-dbagah-bench
	@cp engines/dbagah/kernels.metal $(BUILD_DIR)/dbagah_kernels.metal
	@cp engines/qwen35/kernels.metal $(BUILD_DIR)/qwen35_kernels.metal
	@echo "✓ Built $(BUILD_DIR)/bihaba-dbagah-bench"

supertonic: $(BUILD_DIR)
	@echo "▸ Compiling bihaba-supertonic (Supertonic 3 TTS, Metal + Accelerate, native TTS)..."
	$(CXX) $(CXXFLAGS) -DACCELERATE_NEW_LAPACK engines/supertonic/main.mm $(FRAMEWORKS) -o $(BUILD_DIR)/bihaba-supertonic
	@cp engines/supertonic/kernels.metal $(BUILD_DIR)/supertonic_kernels.metal
	@cp engines/qwen35/vision.metal $(BUILD_DIR)/qwen35_vision.metal
	@echo "✓ Built $(BUILD_DIR)/bihaba-supertonic"

install:
	@./install.sh

uninstall:
	@./uninstall.sh

clean:
	@rm -rf $(BUILD_DIR) python/bihaba_serve/__pycache__
	@echo "✓ Cleaned build artifacts"
