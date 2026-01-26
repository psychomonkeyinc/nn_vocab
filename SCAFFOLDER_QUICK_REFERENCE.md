# Scaffolding Tool - Quick Reference

## One-Page Summary

### What It Is
A **separate repository tool** that exports neural network code snippets from nn_vocab into organized text files for your own programs to use. NOT an AI tool - just a snippet collector and exporter.

### Key Features
- ✅ Browse and select snippets from nn_vocabulary.md
- ✅ "Add Snippet" button interface (CLI or web)
- ✅ Export to plain text file (scaffolding.txt)
- ✅ Clear marking of experimental components
- ✅ User arranges snippets in their own program
- ✅ Zero AI/LLM dependencies

### Architecture
```
nn_vocab (source) → Scaffolder Tool (separate repo) → scaffolding.txt → Your Program
```

### Workflow
1. **Browse** categories (layers, attention, optimizers, etc.)
2. **Select** snippets you need ("Add Snippet" button)
3. **Export** to text file
4. **Use** in your own LLM scaffolding program

### Output Format
```
================================================================================
                    NEURAL NETWORK SCAFFOLDING EXPORT
================================================================================

Generated: 2026-01-26
Source: nn_vocab
Total Snippets: 12

TABLE OF CONTENTS
1. Linear Layer
2. Self-Attention
3. Adam Optimizer
...

################################################################################
# 1. LINEAR LAYER
# Status: Production-Ready
################################################################################

Code:
nn.Linear(in_features=512, out_features=256)

When to use: Classification layers, MLPs, feature transformation
Models: ResNet, BERT, GPT
...
```

### Repository Structure
```
nn_vocab_exporter/          (NEW - separate repo)
├── src/
│   ├── parser.py           # Parse nn_vocabulary.md
│   ├── extractor.py        # Extract code + metadata
│   ├── interface.py        # User interface (CLI/web)
│   └── exporter.py         # Write scaffolding.txt
├── tests/
├── examples/
└── README.md
```

### Current nn_vocab Status
- ✅ 256 component sections
- ✅ 93% have Python code snippets (240/256)
- ✅ 7% experimental/theoretical (no code yet)
- ✅ Experimental sections clearly organized

### Why Separate Repository?
1. **Clean separation** - nn_vocab stays documentation-focused
2. **Independent versioning** - Tool evolves separately
3. **No dependencies added** to vocabulary repo
4. **Easy maintenance** - Different contributor bases
5. **Flexible** - Works with forks/variants

### Interface Options

**Option A: CLI (Simpler)**
```bash
$ python scaffolder.py --source ../nn_vocab/nn_vocabulary.md
Select category: [1] Layers [2] Attention [3] Optimizers
Select component: [1] Linear [2] Embedding [3] Bilinear
Added: Linear Layer
Export to: scaffolding.txt
Done!
```

**Option B: Web Interface (More User-Friendly)**
- Browse categories in sidebar
- Preview snippets in center
- "Add to Export" buttons
- Drag-to-reorder queue
- Export button → generates file

### Experimental Component Marking
```
################################################################################
# QUANTUM NEURAL NETWORK
# Status: ⚠️  EXPERIMENTAL - Theoretical/Research Only
################################################################################

⚠️ WARNING: This component is experimental and may not have stable implementations.
```

### File Format Options
1. **Plain Text** (.txt) - Universal, simple
2. **Markdown** (.md) - Formatted, GitHub-friendly
3. **JSON** (.json) - Machine-readable, programmatic

### MVP Timeline (Post-Approval)
- Week 1-2: Core parser and extractor
- Week 3: CLI interface and exporter
- Week 4: Testing, docs, examples
- *Optional:* +1-2 weeks for web interface

**Total: 4-6 weeks**

### What It's NOT
- ❌ Not an AI/LLM tool
- ❌ Not a code generator
- ❌ Not integrated into nn_vocab repo
- ❌ Not automatic scaffolding
- ❌ Not a replacement for your program

### What It IS
- ✅ Simple snippet aggregator
- ✅ Text file exporter
- ✅ Component browser
- ✅ Metadata preserver
- ✅ Tool for YOUR scaffolding program

### How Users Integrate It
```python
# User's own scaffolding program
with open('scaffolding.txt', 'r') as f:
    snippets = f.read()

# Send to their LLM prompt builder
prompt = f"Using these components:\n{snippets}\n\nBuild a model for..."
```

### Questions Needing Approval
1. Repository name: `nn_vocab_exporter` or other?
2. Interface: CLI only, web only, or both?
3. Output formats: TXT, MD, JSON, or all three?
4. Integration: Submodule, standalone, or both?
5. Licensing: Same as nn_vocab or different?

---

## Decision Matrix

| Aspect | Recommended | Alternative | Trade-off |
|--------|------------|-------------|-----------|
| **Repository** | Separate | Integrated | Clean separation vs convenience |
| **Interface** | CLI | Web | Simplicity vs user-friendliness |
| **Output** | Plain TXT | JSON/MD | Universal vs structured |
| **Integration** | Submodule | Standalone | Connected vs independent |
| **Name** | nn_vocab_exporter | vocab_scaffolder | Clarity vs brevity |

---

## Key Principles

1. **User Control** - Tool outputs text; user's program handles scaffolding
2. **No Magic** - Simple parsing and formatting, no AI
3. **Clean Separation** - Separate repo keeps nn_vocab clean
4. **Flexibility** - Multiple output formats, customizable
5. **Clarity** - Experimental components clearly marked

---

## Ready for Approval

This outline represents the **proposed plan only**. No changes have been made to the repository. Awaiting approval before creating the new repository and beginning implementation.

**Contact:** Ready for questions, clarifications, or modifications to the plan.
