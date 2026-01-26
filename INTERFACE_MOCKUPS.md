# Interface Mockups - Neural Network Vocabulary Scaffolder

## CLI Interface Mockup

### Main Menu
```
╔══════════════════════════════════════════════════════════════════════════╗
║                 Neural Network Vocabulary Exporter v1.0                  ║
║                                                                          ║
║  Source: /home/user/nn_vocab/nn_vocabulary.md                          ║
║  Parsed: 256 components (240 with code, 16 theoretical)                ║
╚══════════════════════════════════════════════════════════════════════════╝

Select a category to browse:

 [1]  Layer Types & Connectivity              (15 components)
 [2]  Convolutional Variants                  (10 components)
 [3]  Recurrent & Temporal Architectures      (6 components)
 [4]  Attention Mechanisms                    (15 components)
 [5]  Normalization Techniques                (8 components)
 [6]  Activation Functions                    (16 components)
 [7]  Pooling & Downsampling                  (4 components)
 [8]  Optimization Algorithms                 (20 components)
 [9]  Loss Functions                          (18 components)
 [10] Regularization Techniques               (10 components)
 [11] Graph Neural Networks                   (12 components)
 [12] Neuromorphic & Spiking Networks         (4 components)
 [13] Continuous-Time & Liquid Networks       (3 components)
 [14] Generative Models                       (8 components)
 [15] Meta-Learning & Hypernetworks          (4 components)
 [16] Quantum & Optical Networks ⚠️           (2 components, experimental)
 [17] Specialized Architectures               (20 components)
 [18] Hardware-Specific Optimizations         (6 components)
 [19] Theory of Mind & Cognitive Arch.        (8 components)
 [20] Persona Manifolds & Identity           (7 components)
 [21] Guardrails & Safety Mechanisms         (15 components)
 
 [s]  Search components
 [e]  View export queue (0 items)
 [x]  Export and quit
 [q]  Quit without exporting

Choice: _
```

### Category View
```
╔══════════════════════════════════════════════════════════════════════════╗
║  Category: Attention Mechanisms                           [15 components] ║
╚══════════════════════════════════════════════════════════════════════════╝

 [1]  Self-Attention                              ⭐ Common
 [2]  Cross-Attention (Encoder-Decoder)           ⭐ Common
 [3]  Multi-Head Attention (MHA)                  ⭐ Common
 [4]  Bidirectional Attention
 [5]  Causal (Autoregressive) Attention          ⭐ Common
 [6]  Rotary Position Embedding (RoPE)
 [7]  Grouped-Query Attention (GQA)
 [8]  Multi-Query Attention (MQA)
 [9]  FlashAttention                              🚀 Performance
 [10] Sparse Attention
 [11] Linear Attention
 [12] Oscillating Attention                       ⚠️  Experimental
 [13] Sliding Window Attention
 [14] Global + Local Attention (Hybrid)
 [15] Dilated Attention

Actions:
 [1-15]  Preview component
 [a]     Add all to export
 [b]     Back to categories
 [e]     View export queue
 [x]     Export and quit

Choice: _
```

### Component Preview
```
╔══════════════════════════════════════════════════════════════════════════╗
║  Component: Multi-Head Attention (MHA)                                   ║
║  Category: Attention Mechanisms                                          ║
║  Status: Production-Ready ✓                                              ║
╚══════════════════════════════════════════════════════════════════════════╝

What it does:
  Runs multiple attention heads in parallel, each learning different aspects
  of relationships. Concatenates their outputs and projects the result.

The math:
  MultiHead(Q,K,V) = Concat(head₁,...,headₕ)W^O
  where headᵢ = Attention(QWᵢ^Q, KWᵢ^K, VWᵢ^V)

Code snippet:
┌──────────────────────────────────────────────────────────────────────────┐
│ nn.MultiheadAttention(                                                   │
│     embed_dim=512,                                                       │
│     num_heads=8,                                                         │
│     dropout=0.1,                                                         │
│     batch_first=True                                                     │
│ )                                                                        │
└──────────────────────────────────────────────────────────────────────────┘

When to use:
  • Transformers (BERT, GPT, T5)
  • Any sequence-to-sequence task
  • When you need diverse attention patterns

Models using it:
  BERT, GPT (all versions), T5, Vision Transformer (ViT), DALL-E

Papers:
  "Attention Is All You Need" (Vaswani et al., 2017)

Actions:
 [a]  Add to export queue
 [p]  Previous component
 [n]  Next component
 [b]  Back to category
 [e]  View export queue

Choice: _
```

### Export Queue
```
╔══════════════════════════════════════════════════════════════════════════╗
║  Export Queue                                                 [5 items]   ║
╚══════════════════════════════════════════════════════════════════════════╝

Your selected components (in export order):

 1. Linear (Dense / Fully Connected)          [Layer Types]
 2. Embedding                                  [Layer Types]
 3. Multi-Head Attention                       [Attention]
 4. ReLU                                       [Activations]
 5. Adam Optimizer                             [Optimizers]

Actions:
 [r]  Remove item (by number)
 [c]  Clear all
 [m]  Move item (reorder)
 [b]  Back to browsing
 [x]  Export now

Choice: _
```

### Export Screen
```
╔══════════════════════════════════════════════════════════════════════════╗
║  Export Configuration                                                     ║
╚══════════════════════════════════════════════════════════════════════════╝

Ready to export 5 components

Output format:
 [1] Plain Text (.txt)         ← Recommended for LLM scaffolding
 [2] Markdown (.md)
 [3] JSON (.json)

Format choice [1-3]: 1

Output filename (default: scaffolding.txt): my_nn_project.txt

Include in export:
 [y/n] Component descriptions       (y): y
 [y/n] Code snippets                (y): y
 [y/n] Mathematical formulas        (y): n
 [y/n] Usage guidelines             (y): y
 [y/n] Related models               (y): n
 [y/n] Paper references             (y): n

Confirm export? [y/n]: y

████████████████████████ 100% Complete

✓ Exported 5 components to: my_nn_project.txt
✓ File size: 4.2 KB
✓ Format: Plain Text
✓ Experimental components: 0

File location: /home/user/nn_vocab_exporter/output/my_nn_project.txt

Press any key to exit...
```

---

## Web Interface Mockup

### Main Screen Layout
```
┌────────────────────────────────────────────────────────────────────────────┐
│  Neural Network Vocabulary Exporter                        [?] Help  [⚙️]   │
└────────────────────────────────────────────────────────────────────────────┘
┌──────────────────┬────────────────────────────────────┬────────────────────┐
│                  │                                    │                    │
│  CATEGORIES      │  COMPONENT PREVIEW                 │  EXPORT QUEUE      │
│                  │                                    │                    │
│  🔍 Search       │  ┌──────────────────────────────┐  │  5 items selected  │
│  ─────────────   │  │ Multi-Head Attention (MHA)   │  │  ─────────────────│
│                  │  │ Category: Attention          │  │                    │
│  📦 Layers (15)  │  │ Status: ✓ Production-Ready   │  │  1. Linear Layer  │
│  ↳ Linear        │  └──────────────────────────────┘  │     [↑↓] [×]      │
│  ↳ Sparse        │                                    │                    │
│  ↳ Embedding ✓   │  What it does:                     │  2. Embedding ✓   │
│  ↳ Bilinear      │  Runs multiple attention heads...  │     [↑↓] [×]      │
│                  │                                    │                    │
│  🔍 Conv. (10)   │  Code:                             │  3. Multi-Head... │
│                  │  ┌────────────────────────────┐    │     [↑↓] [×]      │
│  ⚡ Attention(15)│  │nn.MultiheadAttention(      │    │                    │
│  ↳ Self-Attn ✓  │  │  embed_dim=512,            │    │  4. ReLU          │
│  ↳ Multi-Head ← │  │  num_heads=8,              │    │     [↑↓] [×]      │
│  ↳ FlashAttn     │  │  dropout=0.1               │    │                    │
│  ↳ Sparse        │  │)                           │    │  5. Adam          │
│                  │  └────────────────────────────┘    │     [↑↓] [×]      │
│  🎯 Activations  │                                    │                    │
│  ↳ ReLU ✓        │  When to use:                      │  ─────────────────│
│  ↳ GELU          │  • Transformers (BERT, GPT)        │                    │
│  ↳ Swish         │  • Sequence-to-sequence tasks      │  [ Clear All ]    │
│                  │  • Diverse attention patterns      │                    │
│  🎲 Optimizers   │                                    │  [Export Queue]   │
│  ↳ Adam ✓        │  Models: BERT, GPT, T5, ViT       │                    │
│  ↳ AdamW         │                                    │                    │
│  ↳ SGD           │  [ Add to Queue ]  [View Details] │                    │
│                  │                                    │                    │
│  ⚠️ Experimental │                                    │                    │
│  ↳ Quantum (2)   │                                    │                    │
│                  │                                    │                    │
└──────────────────┴────────────────────────────────────┴────────────────────┘
```

### Export Dialog
```
┌────────────────────────────────────────────────────────────────────────────┐
│  Export Snippets                                                      [×]  │
├────────────────────────────────────────────────────────────────────────────┤
│                                                                            │
│  Ready to export 5 components                                             │
│                                                                            │
│  Output Format:                                                           │
│    ○ Plain Text (.txt)    ← Recommended for LLM scaffolding              │
│    ○ Markdown (.md)                                                       │
│    ○ JSON (.json)                                                         │
│                                                                            │
│  Filename: [my_nn_project.txt                             ] [Browse...]  │
│                                                                            │
│  Include:                                                                 │
│    ☑ Component descriptions                                              │
│    ☑ Code snippets                                                        │
│    ☐ Mathematical formulas                                               │
│    ☑ Usage guidelines                                                     │
│    ☐ Related models                                                       │
│    ☐ Paper references                                                     │
│                                                                            │
│  Preview:                                                                 │
│  ┌──────────────────────────────────────────────────────────────────┐    │
│  │ =============================================                    │    │
│  │ NEURAL NETWORK SCAFFOLDING EXPORT                                │    │
│  │ Generated: 2026-01-26                                            │    │
│  │ Total Snippets: 5                                                │    │
│  │ =============================================                    │    │
│  │                                                                  │    │
│  │ 1. Linear (Dense / Fully Connected)                             │    │
│  │ 2. Embedding                                                     │    │
│  │ ...                                                              │    │
│  └──────────────────────────────────────────────────────────────────┘    │
│                                                                            │
│                                    [ Cancel ]  [ Export ]                 │
└────────────────────────────────────────────────────────────────────────────┘
```

### Success Dialog
```
┌────────────────────────────────────────────────────────────────────────────┐
│  Export Successful                                                    [×]  │
├────────────────────────────────────────────────────────────────────────────┤
│                                                                            │
│                              ✓ Success!                                   │
│                                                                            │
│  Exported 5 components to:                                                │
│  /home/user/nn_vocab_exporter/output/my_nn_project.txt                   │
│                                                                            │
│  File size: 4.2 KB                                                        │
│  Format: Plain Text                                                       │
│  Experimental components: 0                                               │
│                                                                            │
│  Next steps:                                                              │
│  • Use this file in your LLM scaffolding program                         │
│  • Edit and rearrange snippets as needed                                 │
│  • Re-export anytime with different selections                           │
│                                                                            │
│                    [ Open File ]  [ Open Folder ]  [ Done ]              │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## Mobile-Responsive Web View (Optional Future)

### Mobile Screen
```
┌──────────────────────┐
│  NN Vocab Exporter   │
│  ══════════════════  │
│                      │
│  🔍 Search...        │
│                      │
│  ⚡ Quick Actions     │
│  [View Queue (5)] ↗  │
│  [Export Now]        │
│                      │
│  📦 Categories       │
│  ▼ Layers (3/15)     │
│    ✓ Linear          │
│    ✓ Embedding       │
│    ✓ Bilinear        │
│  ▶ Convolutions      │
│  ▼ Attention (2/15)  │
│    ✓ Multi-Head      │
│    ✓ Self-Attention  │
│  ▶ Activations       │
│  ▶ Optimizers        │
│                      │
│  ════════════════════│
│                      │
│  Current: Multi-Head │
│  Attention (MHA)     │
│  ────────────────────│
│  Status: Production ✓│
│                      │
│  [View Details] ↗    │
│  [Add to Queue]      │
│                      │
└──────────────────────┘
```

---

## Search Interface Mockup

### CLI Search
```
╔══════════════════════════════════════════════════════════════════════════╗
║  Search Components                                                       ║
╚══════════════════════════════════════════════════════════════════════════╝

Search query: attention

Found 15 results:

 [1]  Self-Attention                      [Attention Mechanisms]
 [2]  Cross-Attention                     [Attention Mechanisms]
 [3]  Multi-Head Attention                [Attention Mechanisms]
 [4]  Causal Attention                    [Attention Mechanisms]
 [5]  Sparse Attention                    [Attention Mechanisms]
 [6]  FlashAttention                      [Attention Mechanisms] 🚀
 [7]  Linear Attention                    [Attention Mechanisms]
 [8]  Sliding Window Attention            [Attention Mechanisms]
 ...

Filter results:
 [m] Filter by model (e.g., "BERT")
 [c] Filter by category
 [s] New search
 [b] Back to main menu

Choose component [1-15] or action: _
```

### Web Search
```
┌────────────────────────────────────────────────────────────────────────────┐
│  🔍  attention                                             [×]  [Search]    │
├────────────────────────────────────────────────────────────────────────────┤
│                                                                            │
│  Found 15 results                                   Filter: [All] [▼]     │
│                                                                            │
│  ┌──────────────────────────────────────────────────────────────────────┐ │
│  │ ⚡ Self-Attention                                    [Add to Queue] │ │
│  │    Category: Attention Mechanisms                                   │ │
│  │    Models: BERT, GPT, T5, ViT                                       │ │
│  │    "Core mechanism for transformers..."                             │ │
│  └──────────────────────────────────────────────────────────────────────┘ │
│                                                                            │
│  ┌──────────────────────────────────────────────────────────────────────┐ │
│  │ ⚡ Multi-Head Attention (MHA)                        [Add to Queue] │ │
│  │    Category: Attention Mechanisms                                   │ │
│  │    Models: BERT, GPT, T5, DALL-E                                    │ │
│  │    "Runs multiple attention heads in parallel..."                   │ │
│  └──────────────────────────────────────────────────────────────────────┘ │
│                                                                            │
│  ┌──────────────────────────────────────────────────────────────────────┐ │
│  │ 🚀 FlashAttention                                    [Add to Queue] │ │
│  │    Category: Attention Mechanisms                                   │ │
│  │    "Memory-efficient attention implementation..."                   │ │
│  └──────────────────────────────────────────────────────────────────────┘ │
│                                                                            │
│  ... 12 more results                                                      │
│                                                                            │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## Legend & Icons

### Status Icons
- ✓ Production-Ready (stable, widely used)
- 🚀 Performance Optimized (special efficiency features)
- ⭐ Common (frequently used in popular models)
- ⚠️ Experimental (theoretical or cutting-edge research)
- 🔬 Research (active research, not production-ready)
- 📦 Core Component (fundamental building block)

### Category Icons
- 📦 Layers & Connectivity
- 🔍 Convolutional Variants
- 🔄 Recurrent & Temporal
- ⚡ Attention Mechanisms
- 📊 Normalization
- 🎯 Activation Functions
- 🎲 Optimization
- 📉 Loss Functions
- 🛡️ Regularization
- 🕸️ Graph Neural Networks
- 🧠 Neuromorphic & Spiking
- ⏱️ Continuous-Time
- 🎨 Generative Models
- 🔧 Meta-Learning
- ⚛️ Quantum & Optical
- 🏗️ Specialized Architectures
- 💻 Hardware Optimization
- 🤔 Theory of Mind
- 👤 Persona & Identity
- 🛡️ Guardrails & Safety

---

## Color Scheme (Web Interface)

### Light Mode
- Background: #FFFFFF
- Sidebar: #F5F5F5
- Headers: #2C3E50
- Accent: #3498DB (blue)
- Success: #27AE60 (green)
- Warning: #F39C12 (orange)
- Danger: #E74C3C (red)
- Experimental: #F39C12 (orange)

### Dark Mode
- Background: #1E1E1E
- Sidebar: #252526
- Headers: #CCCCCC
- Accent: #4FC3F7 (light blue)
- Success: #66BB6A (light green)
- Warning: #FFA726 (light orange)
- Danger: #EF5350 (light red)
- Experimental: #FFA726 (light orange)

---

## Accessibility Features

### CLI
- ✓ Keyboard-only navigation
- ✓ Screen reader friendly (plain text)
- ✓ Clear numbering for all options
- ✓ Consistent command structure

### Web
- ✓ WCAG 2.1 AA compliant
- ✓ Keyboard navigation (Tab, Enter, Arrows)
- ✓ Screen reader support (ARIA labels)
- ✓ High contrast mode
- ✓ Resizable text
- ✓ Focus indicators

---

## User Flow Diagram

```
Start
  │
  ├─→ Browse Categories
  │     │
  │     ├─→ Select Category
  │     │     │
  │     │     ├─→ View Components
  │     │     │     │
  │     │     │     ├─→ Preview Component
  │     │     │     │     │
  │     │     │     │     ├─→ Add to Queue ─┐
  │     │     │     │     │                  │
  │     │     │     │     └─→ Back           │
  │     │     │     │                        │
  │     │     │     └─→ Back                 │
  │     │     │                              │
  │     │     └─→ Back                       │
  │     │                                    │
  │     └─→ Search Components ──────────────┤
  │           │                              │
  │           └─→ Select from Results ───────┤
  │                                          │
  ├─→ View Export Queue ←───────────────────┘
  │     │
  │     ├─→ Remove Items
  │     ├─→ Reorder Items
  │     ├─→ Clear All
  │     └─→ Export
  │           │
  │           ├─→ Configure Format
  │           │     │
  │           │     └─→ Generate File
  │           │           │
  │           │           └─→ Success ───→ Done
  │           │
  │           └─→ Cancel
  │
  └─→ Quit
```

---

## Technical Notes

### CLI Implementation
- Use Python `rich` library for enhanced terminal UI (optional)
- Or plain `input()`/`print()` for maximum compatibility
- Session state saved to temp file for crash recovery

### Web Implementation
- Single-page application (React or vanilla JS)
- No backend required (reads files via file input)
- LocalStorage for session persistence
- Drag-and-drop for reordering (SortableJS)

### Performance
- Lazy loading for large category lists
- Instant search with debouncing (300ms)
- Virtual scrolling for 200+ components
- Progress indicators for export (if >50 snippets)

---

This mockup demonstrates the proposed user experience for both CLI and web interfaces. The design prioritizes:
1. **Clarity** - Easy to understand at a glance
2. **Efficiency** - Minimal clicks/keystrokes to accomplish tasks
3. **Flexibility** - Multiple ways to find and add components
4. **Safety** - Clear confirmation before export
5. **Feedback** - Always show current state and options
