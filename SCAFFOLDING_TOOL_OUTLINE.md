# Scaffolding Tool Proposal - Neural Network Vocabulary Snippet Exporter

## Executive Summary

This document outlines a proposed scaffolding tool that allows users to export neural network code snippets from the nn_vocab repository into a text file for LLM scaffolding purposes. The tool is designed as a **separate repository** that interfaces with nn_vocab, providing a simple "add snippet" button system that collects snippets into an organized text file for user's own programs to consume.

**Key Principle:** This is NOT an AI tool - it's a simple snippet aggregator and exporter that creates structured text files.

---

## Current State Assessment

### Repository Status
- **Total Sections:** 256 neural network component/technique sections
- **Code Coverage:** 93% have Python implementation snippets (240/256)
- **Experimental Marking:** Currently organized through section placement (theoretical sections, advanced concepts)
- **File Structure:** Single large markdown file (nn_vocabulary.md, ~6200 lines)

### Sections Without Snippets (7%)
These are primarily:
- Theoretical/conceptual sections (quantum neural networks, consciousness-aware tokenization)
- Legal/patent sections (patent-blocked technologies)
- Emerging research without established implementations
- Abstract modules (emotional state space, theory of mind)

---

## Proposed Architecture

### Design Philosophy
1. **Separate Repository:** Keep scaffolding tool independent from core vocabulary
2. **No AI/LLM:** Simple text aggregation and formatting
3. **User Control:** Users arrange and organize snippets in their own programs
4. **Minimal Dependencies:** Lightweight tool with basic file I/O
5. **Format Agnostic:** Output plain text that any program can consume

### High-Level Components

```
┌─────────────────────────────────────────────────────────────┐
│                   nn_vocab_scaffolder                       │
│                    (Separate Repo)                          │
└─────────────────────────────────────────────────────────────┘
                            │
                            │ reads from
                            ↓
┌─────────────────────────────────────────────────────────────┐
│              nn_vocab Repository (Source)                    │
│                   nn_vocabulary.md                           │
└─────────────────────────────────────────────────────────────┘
                            │
                            │ parses & extracts
                            ↓
┌─────────────────────────────────────────────────────────────┐
│               Snippet Selection Interface                    │
│  • Browse sections                                           │
│  • "Add Snippet" button for each component                  │
│  • Preview code before adding                               │
│  • Track what's been added                                  │
└─────────────────────────────────────────────────────────────┘
                            │
                            │ exports to
                            ↓
┌─────────────────────────────────────────────────────────────┐
│              Output: scaffolding.txt                         │
│  • Selected snippets in order                               │
│  • Section headers and metadata                             │
│  • User can rearrange in their own program                  │
└─────────────────────────────────────────────────────────────┘
```

---

## Proposed Repository Structure

### New Repository: `nn_vocab_scaffolder`

```
nn_vocab_scaffolder/
├── README.md                          # Installation & usage docs
├── LICENSE                            # Open source license
├── requirements.txt                   # Minimal dependencies (markdown parser)
├── .gitignore
│
├── src/
│   ├── parser.py                      # Parse nn_vocabulary.md
│   ├── snippet_extractor.py           # Extract code blocks & metadata
│   ├── interface.py                   # CLI or simple web interface
│   └── exporter.py                    # Write to scaffolding.txt
│
├── tests/
│   ├── test_parser.py
│   ├── test_extractor.py
│   └── test_exporter.py
│
├── examples/
│   ├── sample_output.txt              # Example of generated file
│   └── workflow_example.md            # How to use the tool
│
└── output/                            # Default export directory
    └── .gitkeep
```

---

## Detailed Component Design

### 1. Parser Module (`parser.py`)

**Purpose:** Read and parse nn_vocabulary.md structure

**Functionality:**
- Identify all `###` level sections (component definitions)
- Extract section metadata:
  - Component name
  - Description ("What it does")
  - Mathematical formulation
  - Code snippets
  - When to use
  - Related models
  - Papers/references
- Handle experimental/theoretical markers
- Build index of all available components

**Output Format:**
```python
{
    "section_name": "Linear (Dense / Fully Connected)",
    "description": "Matrix multiplication + bias...",
    "code_blocks": ["nn.Linear(in_features=512...)"],
    "math": "y = xW^T + b...",
    "when_to_use": "Final classification layers...",
    "models": ["ResNet", "BERT", "GPT"],
    "experimental": False,
    "line_number": 1622
}
```

### 2. Snippet Extractor (`snippet_extractor.py`)

**Purpose:** Extract and format code snippets

**Functionality:**
- Identify Python code blocks (```python ... ```)
- Extract inline comments and context
- Preserve formatting and indentation
- Add metadata headers to snippets
- Tag experimental snippets clearly

**Output Format:**
```
# ========================================
# Component: Linear (Dense / Fully Connected)
# Category: Layer Types & Connectivity
# Experimental: No
# ========================================

# What it does: Matrix multiplication + bias. Maps input to output via learned weights.

# Code:
nn.Linear(in_features=512, out_features=256, bias=True)

# When to use: Final classification layers, MLPs, feature transformation
# Models: ResNet, BERT, GPT, ViT
```

### 3. Interface Module (`interface.py`)

**Purpose:** Provide user interface for snippet selection

**Two Interface Options:**

#### Option A: Command-Line Interface (Recommended - Simpler)
```bash
$ python scaffolder.py --source ../nn_vocab/nn_vocabulary.md

Available categories:
1. Layer Types & Connectivity (15 components)
2. Convolutional Variants (10 components)
3. Recurrent & Temporal Architectures (6 components)
4. Attention Mechanisms (15 components)
...

Select category [1-25]: 1

Components in "Layer Types & Connectivity":
1. Linear (Dense / Fully Connected)
2. Sparse Linear
3. Bilinear
4. Embedding
...

Select component [1-15, 'a' for all, 'q' to finish]: 1
Added: Linear (Dense / Fully Connected)

Select component [1-15, 'a' for all, 'q' to finish]: 4
Added: Embedding

Select component [1-15, 'a' for all, 'q' to finish]: q

Export to: scaffolding.txt
Done! 2 snippets exported.
```

#### Option B: Simple Web Interface (More User-Friendly)
- Single-page web app (HTML + minimal JavaScript)
- Category browser on left sidebar
- Snippet preview in center
- "Add to Export" button for each snippet
- Export queue on right sidebar with drag-to-reorder
- "Export All" button generates scaffolding.txt
- **No backend needed** - runs entirely in browser with local file system access

### 4. Exporter Module (`exporter.py`)

**Purpose:** Generate final scaffolding.txt file

**Functionality:**
- Combine selected snippets in user's chosen order
- Add clear section separators
- Include table of contents at top
- Add metadata footer (date, source, version)
- Validate output formatting
- Optionally support multiple output formats (txt, md, json)

**Output Structure:**
```
================================================================================
                    NEURAL NETWORK SCAFFOLDING EXPORT
================================================================================

Generated: 2026-01-26
Source: nn_vocab (github.com/psychomonkeyinc/nn_vocab)
Total Snippets: 12

--------------------------------------------------------------------------------
TABLE OF CONTENTS
--------------------------------------------------------------------------------
1. Linear (Dense / Fully Connected)
2. Embedding
3. Self-Attention
4. Multi-Head Attention
5. ReLU (Rectified Linear Unit)
...

================================================================================
                              SNIPPETS
================================================================================

################################################################################
# 1. LINEAR (DENSE / FULLY CONNECTED)
# Category: Layer Types & Connectivity
# Status: Production-Ready
################################################################################

What it does:
Matrix multiplication + bias. Maps input to output via learned weights.
Output = xW^T + b where W is the weight matrix and b is the bias vector.

The math:
For input x ∈ ℝ^n, weights W ∈ ℝ^(m×n), bias b ∈ ℝ^m:
y = xW^T + b
Each neuron: y_i = Σ(w_ij * x_j) + b_i

Code:
```python
# PyTorch implementation
nn.Linear(in_features=512, out_features=256, bias=True)
```

When to use:
Final classification layers, MLPs (multi-layer perceptrons), feature transformation

Use cases:
- Image classification heads
- Language model output layers
- Feature transformation in feedforward networks
- Embedding projections

Models using it: ResNet, BERT, GPT, ViT

Papers: "Learning representations by back-propagating errors" (Rumelhart et al., 1986)

################################################################################
# 2. EMBEDDING
# Category: Layer Types & Connectivity
# Status: Production-Ready
################################################################################
...

================================================================================
                           END OF EXPORT
================================================================================
```

---

## User Workflow

### Step 1: Setup
```bash
# Clone scaffolder repo (separate from nn_vocab)
git clone https://github.com/psychomonkeyinc/nn_vocab_scaffolder
cd nn_vocab_scaffolder

# Install minimal dependencies
pip install -r requirements.txt

# Clone or link to nn_vocab source
git clone https://github.com/psychomonkeyinc/nn_vocab ../nn_vocab
```

### Step 2: Browse and Select
```bash
# Run the scaffolder
python src/scaffolder.py --source ../nn_vocab/nn_vocabulary.md

# OR with web interface
python src/web_interface.py --source ../nn_vocab/nn_vocabulary.md
# Opens browser at localhost:8000
```

### Step 3: Select Snippets
- Browse categories (attention mechanisms, optimizers, etc.)
- Preview each component
- Click "Add Snippet" for components you need
- See running list of selected snippets
- Reorder as desired (if using web interface)

### Step 4: Export
```bash
# Generate scaffolding file
Export to: output/my_project_scaffolding.txt

# File is ready for your own program to consume
```

### Step 5: Use in Your Own Program
The generated text file can be:
- Pasted into your LLM prompt builder
- Parsed by your custom scaffolding program
- Rearranged in any text editor
- Integrated into your development workflow

**Example Integration:**
```python
# Your own scaffolding program
with open('scaffolding.txt', 'r') as f:
    snippets = f.read()

# Send to your LLM prompt builder
prompt = f"""
Given these neural network components:
{snippets}

Create a complete model for image classification...
"""
```

---

## Experimental Component Handling

### Clear Marking Strategy

**Current State:** Experimental components are identified by section placement

**Proposed Enhancement:**
1. **Parser identifies experimental sections** based on:
   - Keywords in description ("experimental", "theoretical", "not yet implemented")
   - Section location (Quantum Networks, Theoretical Concepts, etc.)
   - Explicit markers if added to nn_vocab

2. **Export clearly marks experimental:**
   ```
   ################################################################################
   # QUANTUM NEURAL NETWORK
   # Category: Quantum & Optical Networks
   # Status: ⚠️  EXPERIMENTAL - Theoretical/Research Only
   ################################################################################
   
   ⚠️ WARNING: This component is experimental and may not have stable implementations.
   This is theoretical/cutting-edge research without production-ready frameworks.
   
   What it does:
   ...
   ```

3. **Interface warnings:**
   - CLI: Shows "[EXPERIMENTAL]" tag next to component name
   - Web: Orange/yellow highlight for experimental components
   - Export: Separate "Experimental Components" section at bottom

---

## Technical Implementation Details

### Minimal Dependencies
```
# requirements.txt
markdown>=3.4.0      # Parse markdown structure
click>=8.1.0         # CLI interface (optional, for CLI version)
flask>=2.3.0         # Web interface (optional, for web version)
```

### Output Format Options

**1. Plain Text (Default)**
- Simple, universal format
- Easy to parse and manipulate
- Human-readable

**2. Markdown**
- Preserves formatting
- Can be rendered or further processed
- GitHub-friendly

**3. JSON**
- Machine-readable
- Easy to integrate programmatically
- Structured data export

```json
{
  "metadata": {
    "generated": "2026-01-26T20:21:41Z",
    "source": "nn_vocab",
    "version": "1.0",
    "total_snippets": 12
  },
  "snippets": [
    {
      "name": "Linear (Dense / Fully Connected)",
      "category": "Layer Types & Connectivity",
      "experimental": false,
      "description": "Matrix multiplication + bias...",
      "code": "nn.Linear(in_features=512, out_features=256, bias=True)",
      "when_to_use": "Final classification layers...",
      "models": ["ResNet", "BERT", "GPT", "ViT"]
    }
  ]
}
```

---

## Integration with nn_vocab Repository

### Option 1: Submodule Approach (Recommended)
```bash
# In your project
git submodule add https://github.com/psychomonkeyinc/nn_vocab_scaffolder
git submodule add https://github.com/psychomonkeyinc/nn_vocab

# Scaffolder automatically finds nn_vocab if they're siblings
```

### Option 2: Direct Path
```bash
# User specifies path to nn_vocab
python scaffolder.py --source /path/to/nn_vocab/nn_vocabulary.md
```

### Option 3: Remote Fetch (Future Enhancement)
```bash
# Fetch latest nn_vocab from GitHub
python scaffolder.py --fetch-latest
# Downloads nn_vocabulary.md directly from GitHub
```

---

## Benefits of Separate Repository Approach

### 1. **Separation of Concerns**
- nn_vocab remains focused on vocabulary/documentation
- Scaffolder is pure tooling
- No code/dependencies added to vocabulary repo

### 2. **Independent Versioning**
- Tool can evolve without affecting vocabulary
- Vocabulary updates don't break tool
- Clear semantic versioning for tool releases

### 3. **Easier Maintenance**
- Different contributor bases
- Tool bugs don't affect vocabulary
- Can have different release cycles

### 4. **Flexibility**
- Tool can be used with forks/variants of nn_vocab
- Can be adapted for other markdown-based documentation
- Users can customize tool without forking main repo

### 5. **Clear Licensing**
- Vocabulary might have documentation license
- Tool can have software license (MIT/Apache)
- No licensing confusion

---

## File Format Specification

### Scaffolding.txt Format Version 1.0

```
Header Block:
- Tool name and version
- Generation timestamp
- Source repository and commit
- Total snippet count
- Format version

TOC Block:
- Numbered list of all included components
- Category groupings
- Experimental markers

Snippet Blocks:
- Component header (name, category, status)
- Description
- Mathematical formulation
- Code snippets
- Usage guidelines
- Related models/papers
- Clear separators between snippets

Footer Block:
- Export statistics
- License/attribution
- Tool repository link
```

---

## Future Enhancements (Post-MVP)

### Phase 2: Enhanced Features
1. **Search/Filter:** Search snippets by keyword, model name, or use case
2. **Tags:** User-defined tags for organizing snippets
3. **Collections:** Save snippet collections for reuse
4. **Export Templates:** Customizable output templates
5. **Diff Tool:** Compare different nn_vocab versions

### Phase 3: Integration
1. **VS Code Extension:** Browse and insert snippets in IDE
2. **GitHub Action:** Auto-update scaffolding files on vocabulary changes
3. **API:** Programmatic access to snippet extraction
4. **CLI Pipe:** Unix-style pipeline integration

### Phase 4: Community
1. **Shared Collections:** Community-curated snippet collections
2. **Use Case Templates:** "For image classification, use these 10 components"
3. **Contribution Guidelines:** How to improve scaffolder

---

## Risks and Mitigations

### Risk 1: nn_vocab Format Changes
**Mitigation:** 
- Parser includes format version detection
- Graceful degradation for unknown formats
- Clear error messages when parsing fails
- Version compatibility matrix in README

### Risk 2: Large File Size
**Mitigation:**
- Selective export (only what user needs)
- Compression options for large exports
- Chunked exports by category
- Progress indicators during processing

### Risk 3: Snippet Updates in Source
**Mitigation:**
- Tool shows last update date for each snippet
- Optional: fetch-latest mode gets newest version
- Recommend periodic regeneration
- Version tracking in export file

### Risk 4: User Confusion About "Scaffolding"
**Mitigation:**
- Clear README explaining it's NOT AI
- Examples showing text file output
- Tutorial video/documentation
- Name might emphasize "exporter" over "scaffolder"

---

## Alternative Names (For Consideration)

1. **nn_vocab_exporter** - Clear about what it does
2. **snippet_collector** - Emphasizes collection aspect
3. **vocab_scaffolder** - Shorter, indicates relationship
4. **nn_snippet_toolkit** - Broader tool concept
5. **neural_snippet_builder** - Emphasizes building/construction

Recommendation: **`nn_vocab_exporter`** - Most descriptive and clear

---

## Success Criteria

### MVP Success Metrics:
1. ✅ Correctly parses 95%+ of nn_vocabulary.md sections
2. ✅ Extracts all Python code blocks with metadata
3. ✅ Generates valid, formatted scaffolding.txt
4. ✅ CLI interface is intuitive and fast (<5 min to export 10 snippets)
5. ✅ Clear experimental component marking
6. ✅ Zero dependencies on AI/LLM services
7. ✅ Documentation complete with examples

### User Experience Goals:
- First-time user can export snippets in <10 minutes
- No technical knowledge required beyond basic command line
- Output file is immediately useful (no post-processing needed)
- Errors are clear and actionable

---

## Timeline Estimate (Post-Approval)

### Phase 1: Core Development (2-3 weeks)
- Week 1: Parser and extractor modules
- Week 2: CLI interface and exporter
- Week 3: Testing and documentation

### Phase 2: Polish (1 week)
- Documentation and examples
- Error handling and edge cases
- README and usage guides

### Phase 3: Optional Web Interface (1-2 weeks)
- Simple HTML/JS interface
- Drag-and-drop reordering
- Export button and preview

**Total MVP: 4-6 weeks** (depending on interface choice)

---

## Questions for Approval

Before proceeding, please confirm:

1. ✅ **Separate repository approach** acceptable?
2. ✅ **CLI interface** sufficient, or want web interface too?
3. ✅ **Output format preference:** Plain text, Markdown, JSON, or all three?
4. ✅ **Experimental marking strategy:** Automatic detection or manual tagging?
5. ✅ **Repository name preference:** `nn_vocab_exporter` or other?
6. ✅ **Licensing:** Same as nn_vocab or different?
7. ✅ **Integration:** Submodule, standalone, or both?

---

## Conclusion

This scaffolding tool proposal provides a **simple, focused solution** for exporting neural network code snippets from nn_vocab into structured text files. By keeping it as a separate repository with minimal dependencies and no AI components, it remains a pure utility tool that users can integrate into their own workflows.

The tool respects the principle that users should have control over their own programs and scaffolding processes, while providing a convenient way to extract and organize the valuable code snippets from the nn_vocab repository.

**Next Steps:**
1. Await approval on design decisions
2. Create new repository: `nn_vocab_exporter`
3. Implement parser and extractor modules
4. Build CLI interface
5. Write comprehensive tests
6. Document usage and examples
7. Release MVP v1.0

**Repository stays clean and untouched until approval received.**
