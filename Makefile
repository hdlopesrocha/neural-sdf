# Terrain SDF Learning - independent C++20 / Python / Vulkan project.
# Workflows:
#   make            build native library, tools and shaders
#   make test       run C++ and Python test suites
#   make test-cpp   run C++ tests only
#   make test-python run Python tests only
#   make shaders    compile GLSL compute shaders to bin/shaders/*.spv
#   make docs       compile all LaTeX reports in docs/ to PDF
#   make bench      run the benchmark drivers
#   make clean      remove build artifacts

CXX ?= g++
PYTHON ?= python3
BUILD ?= release

CXXFLAGS_COMMON := -std=c++20 -Wall -Wextra -Wshadow -Wno-unused-parameter -pthread -Isrc -I.
ifeq ($(BUILD),debug)
  CXXFLAGS := $(CXXFLAGS_COMMON) -O0 -g -DDEBUG
else
  CXXFLAGS := $(CXXFLAGS_COMMON) -O2 -DNDEBUG
endif

PKG_CONFIG ?= pkg-config
HAVE_VULKAN := $(shell $(PKG_CONFIG) --exists vulkan 2>/dev/null && echo 1 || echo 0)
HAVE_GDAL := $(shell $(PKG_CONFIG) --exists gdal 2>/dev/null && echo 1 || echo 0)

ifeq ($(HAVE_VULKAN),1)
  CXXFLAGS += -DTSL_HAVE_VULKAN -Ithird_party/vulkan_c/include
  VULKAN_LIBS := $(shell $(PKG_CONFIG) --libs vulkan 2>/dev/null)
else
  VULKAN_LIBS :=
endif
ifeq ($(HAVE_GDAL),1)
  CXXFLAGS += -DTSL_HAVE_GDAL $(shell $(PKG_CONFIG) --cflags gdal 2>/dev/null)
  GDAL_LIBS := $(shell $(PKG_CONFIG) --libs gdal 2>/dev/null)
else
  GDAL_LIBS :=
endif

LIBS := $(VULKAN_LIBS) $(GDAL_LIBS) -lm -pthread
INCLUDES := -Isrc -I.

# Library sources: everything under src/ except tool entry points.
LIB_SOURCES := $(filter-out src/tools/%,$(shell find src -name '*.cpp' 2>/dev/null | sort))
LIB_OBJECTS := $(patsubst %.cpp,build/obj/%.o,$(LIB_SOURCES))

TOOL_NAMES := tsl-data tsl-inspect tsl-run tsl-render
TOOL_BINS := $(addprefix bin/,$(TOOL_NAMES))

TEST_SOURCES := $(wildcard tests/cpp/*.cpp)
TEST_OBJECTS := $(patsubst %.cpp,build/test/%.o,$(TEST_SOURCES))

SHADER_SOURCES := $(wildcard shaders/*.comp) $(wildcard shaders/*.glsl)
SHADER_SPVS := $(patsubst shaders/%.comp,bin/shaders/%.spv,$(wildcard shaders/*.comp))

GLSL_COMPILER := $(shell command -v glslc 2>/dev/null || command -v glslangValidator 2>/dev/null)
PYTHONPATH := $(CURDIR)/python

.PHONY: all lib tools shaders test test-cpp test-python fixtures docs bench clean info

all: lib tools shaders

info:
	@echo "BUILD=$(BUILD) HAVE_VULKAN=$(HAVE_VULKAN) HAVE_GDAL=$(HAVE_GDAL) GLSL=$(GLSL_COMPILER)"

lib: build/libtsl.a

build/libtsl.a: $(LIB_OBJECTS)
	@mkdir -p $(dir $@)
	@ar rcs $@ $^
	@echo "Built $@ ($(words $(LIB_OBJECTS)) objects)"

build/obj/%.o: %.cpp
	@mkdir -p $(dir $@)
	@$(CXX) $(CXXFLAGS) -MMD -MP $(INCLUDES) -c $< -o $@

-include $(LIB_OBJECTS:.o=.d)

tools: $(TOOL_BINS)

bin/tsl-%: build/obj/src/tools/tsl_%.o build/libtsl.a
	@mkdir -p bin
	@$(CXX) $(CXXFLAGS) $< build/libtsl.a -o $@ $(LIBS)
	@echo "Linked $@"

shaders: $(SHADER_SPVS)

bin/shaders/%.spv: shaders/%.comp
	@mkdir -p $(dir $@)
	@if [ -z "$(GLSL_COMPILER)" ]; then echo "glslc/glslangValidator not found; cannot compile $<"; exit 1; fi
	@if echo "$(GLSL_COMPILER)" | grep -q glslangValidator; then \
		$(GLSL_COMPILER) -V --target-env vulkan1.3 $< -o $@; \
	else \
		$(GLSL_COMPILER) --target-env=vulkan1.3 -O $< -o $@; \
	fi
	@echo "Compiled shader $@"

build/test/%.o: %.cpp
	@mkdir -p $(dir $@)
	@$(CXX) $(CXXFLAGS) -MMD -MP $(INCLUDES) -c $< -o $@

-include $(TEST_OBJECTS:.o=.d)

build/tsl_tests: $(TEST_OBJECTS) build/libtsl.a
	@mkdir -p build
	@$(CXX) $(CXXFLAGS) $(TEST_OBJECTS) build/libtsl.a -o $@ $(LIBS)

tests/python/fixtures/fixtures.json: tests/python/make_fixtures.py $(shell find python/terrain_learning -name '*.py' 2>/dev/null)
	@PYTHONPATH=$(PYTHONPATH) $(PYTHON) tests/python/make_fixtures.py

fixtures: tests/python/fixtures/fixtures.json

test-cpp: build/tsl_tests shaders fixtures
	@TSL_ROOT=$(CURDIR) ./build/tsl_tests

test-python: tools shaders
	@PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m unittest discover -s tests/python -p 'test_*.py' -v

test: tools shaders test-cpp test-python

docs:
	@mkdir -p build/tex docs
	@for f in docs/*.tex; do \
		base=$$(basename $$f .tex); \
		( cd docs && pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../build/tex $$base.tex > ../build/tex/$$base.log 2>&1 && \
		  pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../build/tex $$base.tex > ../build/tex/$$base.log 2>&1 && \
		  cp ../build/tex/$$base.pdf $$base.pdf && echo "docs: $$base.pdf" ) || { echo "docs FAILED: $$base"; grep -n -E '^!' -A4 build/tex/$$base.log | head -12; exit 1; }; \
	done

bench:
	@PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m terrain_learning benchmark run --config configs/benchmark_full.json

clean:
	@rm -rf build bin
	@find . -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true
	@echo "Cleaned build/, bin/ and __pycache__"
