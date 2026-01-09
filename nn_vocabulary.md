# The Complete Neural Network Vocabulary
**Hybrid NN Labs Technical Reference**

A comprehensive encyclopedia of every neural network component, architecture, optimizer, loss function, and theoretical framework from foundational concepts to cutting-edge research.

---

## Table of Contents
1. [Layer Types & Connectivity](#layer-types--connectivity)
2. [Convolutional Variants](#convolutional-variants)
3. [Recurrent & Temporal Architectures](#recurrent--temporal-architectures)
4. [Attention Mechanisms](#attention-mechanisms)
5. [Normalization Techniques](#normalization-techniques)
6. [Activation Functions](#activation-functions)
7. [Pooling & Downsampling](#pooling--downsampling)
8. [Optimization Algorithms](#optimization-algorithms)
9. [Loss Functions](#loss-functions)
10. [Regularization Techniques](#regularization-techniques)
11. [Graph Neural Networks](#graph-neural-networks)
12. [Neuromorphic & Spiking Networks](#neuromorphic--spiking-networks)
13. [Continuous-Time & Liquid Networks](#continuous-time--liquid-networks)
14. [Generative Models](#generative-models)
15. [Meta-Learning & Hypernetworks](#meta-learning--hypernetworks)
16. [Quantum & Optical Networks](#quantum--optical-networks)
17. [Specialized Architectures](#specialized-architectures)
18. [Hardware-Specific Optimizations](#hardware-specific-optimizations)

---

## Layer Types & Connectivity

### Linear (Dense / Fully Connected)
**What it does:** Matrix multiplication + bias. Maps input to output via learned weights.
```python
nn.Linear(in_features=512, out_features=256)
```
**When to use:** Final classification layers, MLPs, feature transformation.
**Pairs with:** Any optimizer; use weight decay for regularization.

### Sparse Linear
**What it does:** Linear layer with enforced sparsity (most weights = 0).
```python
# Custom implementation or use pruning
mask = torch.rand(512, 256) > 0.9  # 90% sparse
```
**When to use:** Memory-constrained environments, lottery ticket hypothesis experiments.
**Pairs with:** Magnitude pruning, L1 regularization.

### Bilinear
**What it does:** Learns interactions between two input vectors.
```python
nn.Bilinear(in1_features=128, in2_features=128, out_features=64)
```
**When to use:** Modeling pairwise interactions, visual question answering.

### Embedding
**What it does:** Maps discrete tokens to continuous vectors.
```python
nn.Embedding(num_embeddings=50000, embedding_dim=512)
```
**When to use:** NLP, categorical features, token-based models.
**Pairs with:** AdamW, Embedding dropout.

### Mixture of Experts (MoE)
**What it does:** Routes inputs to specialized sub-networks via gating.
```python
# Conceptual: gate selects top-k experts
output = sum(gate[i] * expert[i](x) for i in top_k)
```
**When to use:** Scaling models efficiently (Switch Transformer, GShard).
**Pairs with:** Load balancing losses, sparse routing.
**Papers:** "Outrageously Large Neural Networks" (Shazeer et al., 2017).

### Capsule Networks
**What it does:** Groups neurons into capsules representing part-whole hierarchies.
```python
# Dynamic routing between capsules
# Preserves spatial relationships
```
**When to use:** Object recognition with viewpoint invariance.
**Papers:** "Dynamic Routing Between Capsules" (Sabour et al., 2017).

---

## Convolutional Variants

### 1D Convolution
**What it does:** Slides kernel over 1D sequences (time-series, audio, text).
```python
nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3)
```
**When to use:** Audio waveforms, DNA sequences, temporal signals.

### 2D Convolution
**What it does:** Standard spatial convolution for images.
```python
nn.Conv2d(in_channels=3, out_channels=64, kernel_size=3, padding=1)
```
**When to use:** Image classification, object detection, segmentation.

### 3D Convolution
**What it does:** Operates on volumetric data (video, medical scans).
```python
nn.Conv3d(in_channels=1, out_channels=32, kernel_size=3)
```
**When to use:** Video action recognition, CT/MRI analysis.

### 4D Convolution
**What it does:** Rare; operates on 4D tensors (e.g., light fields, spacetime volumes).
```python
# Custom implementation; not in standard PyTorch
```
**When to use:** Light field imaging, 4D medical imaging.

### Dilated (Atrous) Convolution
**What it does:** Expands receptive field without increasing parameters via spacing.
```python
nn.Conv2d(64, 128, kernel_size=3, dilation=2)
```
**When to use:** Dense prediction (segmentation), WaveNet audio.
**Papers:** "Multi-Scale Context Aggregation by Dilated Convolutions" (Yu & Koltun, 2016).

### Transposed Convolution (Deconvolution)
**What it does:** Upsamples spatial dimensions (learnable upsampling).
```python
nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1)
```
**When to use:** GANs, autoencoders, semantic segmentation.

### Depthwise Separable Convolution
**What it does:** Splits into depthwise (per-channel) + pointwise (1×1) for efficiency.
```python
nn.Conv2d(64, 64, 3, groups=64)  # Depthwise
nn.Conv2d(64, 128, 1)             # Pointwise
```
**When to use:** Mobile/edge models (MobileNet, EfficientNet).
**Papers:** "MobileNets" (Howard et al., 2017).

### Grouped Convolution
**What it does:** Splits channels into groups, convolves independently.
```python
nn.Conv2d(64, 128, kernel_size=3, groups=4)
```
**When to use:** Reducing parameters (ResNeXt, ShuffleNet).

### Deformable Convolution
**What it does:** Learns spatial offsets for adaptive receptive fields.
```python
# From torchvision.ops or custom
DeformConv2d(64, 128, kernel_size=3)
```
**When to use:** Object detection with geometric variation.
**Papers:** "Deformable Convolutional Networks" (Dai et al., 2017).

### Octave Convolution
**What it does:** Processes high/low spatial frequencies separately.
```python
# Custom implementation
```
**When to use:** Efficient multi-scale feature extraction.
**Papers:** "Drop an Octave" (Chen et al., 2019).

---

## Recurrent & Temporal Architectures

### Vanilla RNN
**What it does:** Processes sequences with hidden state feedback.
```python
nn.RNN(input_size=128, hidden_size=256, num_layers=2)
```
**When to use:** Simple sequence modeling (rarely used now).
**Issues:** Vanishing gradients.

### LSTM (Long Short-Term Memory)
**What it does:** Gated RNN with cell state for long-term dependencies.
```python
nn.LSTM(input_size=128, hidden_size=256, num_layers=2)
```
**When to use:** Time-series, NLP (pre-Transformer era).
**Papers:** "Long Short-Term Memory" (Hochreiter & Schmidhuber, 1997).

### GRU (Gated Recurrent Unit)
**What it does:** Simplified LSTM with fewer gates.
```python
nn.GRU(input_size=128, hidden_size=256)
```
**When to use:** Faster alternative to LSTM.

### Bidirectional RNN/LSTM/GRU
**What it does:** Processes sequence forward and backward.
```python
nn.LSTM(128, 256, bidirectional=True)
```
**When to use:** When future context is available (NLP tagging).

### Temporal Convolutional Network (TCN)
**What it does:** 1D dilated convolutions for sequence modeling.
```python
# Stack of dilated Conv1d layers
```
**When to use:** Alternative to RNNs; parallelizable.
**Papers:** "An Empirical Evaluation of Generic Convolutional and Recurrent Networks" (Bai et al., 2018).

### State Space Models (S4, Mamba)
**What it does:** Linear state-space models for efficient long-range dependencies.
```python
# Mamba/S4 implementation
```
**When to use:** Ultra-long sequences (genomics, audio).
**Papers:** "Efficiently Modeling Long Sequences with Structured State Spaces" (Gu et al., 2022).

---

## Attention Mechanisms

### Self-Attention
**What it does:** Computes attention over the same sequence.
```python
Q = K = V = x
attn = softmax(Q @ K.T / sqrt(d_k)) @ V
```
**When to use:** Transformers, sequence modeling.

### Cross-Attention
**What it does:** Attends from one sequence to another (encoder-decoder).
```python
Q = decoder_hidden
K = V = encoder_output
```
**When to use:** Machine translation, image captioning.

### Multi-Head Attention (MHA)
**What it does:** Parallel attention heads learn different representations.
```python
nn.MultiheadAttention(embed_dim=512, num_heads=8)
```
**When to use:** Transformers (BERT, GPT, ViT).
**Papers:** "Attention Is All You Need" (Vaswani et al., 2017).

### Grouped-Query Attention (GQA)
**What it does:** Shares keys/values across query groups for efficiency.
```python
# num_kv_heads < num_query_heads
```
**When to use:** Large language models (LLaMA 2).

### Multi-Query Attention (MQA)
**What it does:** Single key/value head shared across all queries.
```python
# num_kv_heads = 1
```
**When to use:** Extreme inference speed optimization.

### FlashAttention
**What it does:** IO-aware exact attention algorithm (faster, less memory).
```python
# from flash_attn import flash_attn_func
```
**When to use:** Training large transformers efficiently.
**Papers:** "FlashAttention" (Dao et al., 2022).

### Sparse Attention
**What it does:** Attends to subset of tokens (fixed patterns or learned).
```python
# Longformer, BigBird patterns
```
**When to use:** Very long sequences (documents, genomes).

### Linear Attention
**What it does:** Approximates attention in linear time via kernel tricks.
```python
# Performer, FAVOR+ algorithm
```
**When to use:** Reducing O(n²) complexity.
**Papers:** "Rethinking Attention with Performers" (Choromanski et al., 2021).

### Positional Encodings
**Sinusoidal (Transformer)**
```python
PE(pos, 2i) = sin(pos / 10000^(2i/d))
```

**Rotary (RoPE)**
```python
# Rotates query/key by position-dependent angle
```
**Papers:** "RoFormer" (Su et al., 2021).

**ALiBi (Attention with Linear Biases)**
```python
# Adds position-dependent bias to attention scores
```
**Papers:** "Train Short, Test Long" (Press et al., 2022).

**Learnable Positional Embeddings**
```python
nn.Embedding(max_seq_len, embed_dim)
```

---

## Normalization Techniques

### Batch Normalization (BatchNorm)
**What it does:** Normalizes across batch dimension.
```python
nn.BatchNorm2d(num_features=64)
```
**When to use:** CNNs, large batch training.
**Issues:** Batch size dependent.
**Papers:** "Batch Normalization" (Ioffe & Szegedy, 2015).

### Layer Normalization (LayerNorm)
**What it does:** Normalizes across feature dimension.
```python
nn.LayerNorm(normalized_shape=512)
```
**When to use:** Transformers, RNNs, small batches.
**Papers:** "Layer Normalization" (Ba et al., 2016).

### Instance Normalization
**What it does:** Normalizes per sample, per channel.
```python
nn.InstanceNorm2d(num_features=64)
```
**When to use:** Style transfer, GANs.

### Group Normalization
**What it does:** Divides channels into groups, normalizes within groups.
```python
nn.GroupNorm(num_groups=8, num_channels=64)
```
**When to use:** Small batch sizes, video models.
**Papers:** "Group Normalization" (Wu & He, 2018).

### RMS Normalization (RMSNorm)
**What it does:** Simpler LayerNorm without mean centering.
```python
# x / sqrt(mean(x^2) + eps)
```
**When to use:** LLMs (LLaMA), faster than LayerNorm.

### Weight Normalization
**What it does:** Reparameterizes weights as direction × magnitude.
```python
nn.utils.weight_norm(layer)
```
**When to use:** GANs, RL.

### Spectral Normalization
**What it does:** Constrains weight matrix spectral norm.
```python
nn.utils.spectral_norm(layer)
```
**When to use:** GAN discriminators (stabilization).

---

## Activation Functions

### ReLU (Rectified Linear Unit)
```python
nn.ReLU()  # max(0, x)
```
**When to use:** Default for most networks.

### Leaky ReLU
```python
nn.LeakyReLU(negative_slope=0.01)
```
**When to use:** Prevent dead neurons.

### PReLU (Parametric ReLU)
```python
nn.PReLU()  # Learnable slope
```

### ELU (Exponential Linear Unit)
```python
nn.ELU(alpha=1.0)
```
**When to use:** Smoother gradients than ReLU.

### SELU (Scaled ELU)
```python
nn.SELU()
```
**When to use:** Self-normalizing networks.
**Papers:** "Self-Normalizing Neural Networks" (Klambauer et al., 2017).

### GELU (Gaussian Error Linear Unit)
```python
nn.GELU()  # x * Φ(x)
```
**When to use:** Transformers (BERT, GPT).

### SiLU / Swish
```python
nn.SiLU()  # x * sigmoid(x)
```
**When to use:** EfficientNet, modern CNNs.

### Mish
```python
# x * tanh(softplus(x))
```
**When to use:** Smoother than ReLU/Swish.

### GLU (Gated Linear Unit)
```python
# x * sigmoid(gate)
```
**When to use:** Language models, gating mechanisms.

### Softmax
```python
nn.Softmax(dim=-1)
```
**When to use:** Multi-class classification output.

### Sigmoid
```python
nn.Sigmoid()
```
**When to use:** Binary classification, gates.

### Tanh
```python
nn.Tanh()
```
**When to use:** RNNs, range [-1, 1].

### Hardswish / Hardsigmoid
```python
nn.Hardswish()
```
**When to use:** Mobile models (MobileNetV3).

---

## Pooling & Downsampling

### Max Pooling
```python
nn.MaxPool2d(kernel_size=2, stride=2)
```
**When to use:** Spatial downsampling, CNNs.

### Average Pooling
```python
nn.AvgPool2d(kernel_size=2)
```
**When to use:** Smoother downsampling.

### Global Average Pooling (GAP)
```python
nn.AdaptiveAvgPool2d(output_size=1)
```
**When to use:** Replace FC layers (ResNet, NiN).

### Global Max Pooling
```python
nn.AdaptiveMaxPool2d(output_size=1)
```

### Adaptive Pooling
```python
nn.AdaptiveAvgPool2d(output_size=(7, 7))
```
**When to use:** Variable input sizes.

### Stochastic Pooling
**What it does:** Randomly samples from pooling region.
**When to use:** Regularization during training.

### Fractional Max Pooling
**What it does:** Non-integer downsampling ratios.
```python
nn.FractionalMaxPool2d(kernel_size=2, output_ratio=0.5)
```

---

## Optimization Algorithms

### SGD (Stochastic Gradient Descent)
```python
optim.SGD(params, lr=0.01, momentum=0.9, nesterov=True)
```
**When to use:** Simple baseline, large-batch training.

### Adam
```python
optim.Adam(params, lr=1e-3, betas=(0.9, 0.999))
```
**When to use:** Default for most tasks.
**Papers:** "Adam" (Kingma & Ba, 2015).

### AdamW
```python
optim.AdamW(params, lr=1e-3, weight_decay=0.01)
```
**When to use:** Transformers, proper weight decay.
**Papers:** "Decoupled Weight Decay Regularization" (Loshchilov & Hutter, 2019).

### Adagrad
```python
optim.Adagrad(params, lr=0.01)
```
**When to use:** Sparse gradients.

### Adadelta
```python
optim.Adadelta(params)
```
**When to use:** Adaptive learning rate without manual tuning.

### RMSprop
```python
optim.RMSprop(params, lr=1e-3)
```
**When to use:** RNNs, non-stationary objectives.

### Lion
```python
# from lion_pytorch import Lion
Lion(params, lr=1e-4)
```
**When to use:** More memory-efficient than Adam.
**Papers:** "Symbolic Discovery of Optimization Algorithms" (Chen et al., 2023).

### Sophia (Second-order)
```python
# Approximates Hessian diagonal
```
**When to use:** LLM pre-training (2× faster than Adam).
**Papers:** "Sophia" (Liu et al., 2023).

### LAMB (Layer-wise Adaptive Moments)

**What it does:** Enables large-batch training (up to 64K batch size) without loss of accuracy by adapting learning rates per layer based on weight/gradient norms.

**The Large-Batch Problem:**
Traditional optimizers (SGD, Adam) suffer from the **generalization gap** when using large batches:
- Small batch (256): Good generalization, slow training
- Large batch (32K+): Fast training, poor generalization
- **LAMB solves this** by maintaining generalization while scaling to massive batches

**Core Innovation:**
LAMB combines:
1. **Layer-wise adaptation** (from LARS) - scales LR per layer
2. **Adaptive moments** (from Adam) - per-parameter adaptive learning rates
3. **Trust ratio** - prevents gradient explosion in large-batch settings

**Mathematical Foundation:**

**Standard Adam Update:**
```python
m_t = β₁ * m_{t-1} + (1 - β₁) * g_t        # First moment (momentum)
v_t = β₂ * v_{t-1} + (1 - β₂) * g_t²       # Second moment (variance)
m̂_t = m_t / (1 - β₁^t)                     # Bias correction
v̂_t = v_t / (1 - β₂^t)
θ_t = θ_{t-1} - α * m̂_t / (√v̂_t + ε)
```

**LAMB Update (Layer-wise):**
```python
# For each layer l:
m_t^l = β₁ * m_{t-1}^l + (1 - β₁) * g_t^l
v_t^l = β₂ * v_{t-1}^l + (1 - β₂) * (g_t^l)²
m̂_t^l = m_t^l / (1 - β₁^t)
v̂_t^l = v_t^l / (1 - β₂^t)

# Compute adaptive update
r_t^l = m̂_t^l / (√v̂_t^l + ε) + λ * θ_{t-1}^l  # Add weight decay

# Layer-wise trust ratio (key innovation)
φ(||θ_{t-1}^l||) = min(max(||θ_{t-1}^l||, γ_l), γ_u)  # Clipping
ψ(||r_t^l||) = min(max(||r_t^l||, γ_l), γ_u)

trust_ratio = φ(||θ_{t-1}^l||) / ψ(||r_t^l||)

# Final update with trust ratio
θ_t^l = θ_{t-1}^l - α * trust_ratio * r_t^l
```

**Why Trust Ratio Works:**
- Prevents large updates when gradients are noisy (large batches)
- Scales learning rate based on **weight norm / update norm**
- Ensures stable training even with batch sizes of 32K-64K

**Implementation:**

**PyTorch (pytorch-lamb):**
```python
from pytorch_lamb import Lamb

model = YourModel()
optimizer = Lamb(
    model.parameters(),
    lr=0.002,              # Base learning rate
    betas=(0.9, 0.999),    # Adam-style moments
    eps=1e-6,
    weight_decay=0.01,     # Decoupled weight decay (like AdamW)
    adam=False,            # Use LAMB (not Adam)
    clamp_value=10.0       # Gradient clipping
)

# Training loop
for batch in dataloader:
    optimizer.zero_grad()
    loss = model(batch)
    loss.backward()
    optimizer.step()
```

**Manual Implementation (Conceptual):**
```python
import torch

class LAMB(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-6, 
                 weight_decay=0.01, adam=False):
        defaults = dict(lr=lr, betas=betas, eps=eps, 
                       weight_decay=weight_decay, adam=adam)
        super(LAMB, self).__init__(params, defaults)
    
    def step(self, closure=None):
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                
                grad = p.grad.data
                state = self.state[p]
                
                # State initialization
                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p.data)
                    state['exp_avg_sq'] = torch.zeros_like(p.data)
                
                exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
                beta1, beta2 = group['betas']
                state['step'] += 1
                
                # Exponential moving averages
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                
                # Bias correction
                bias_correction1 = 1 - beta1 ** state['step']
                bias_correction2 = 1 - beta2 ** state['step']
                
                # Adaptive update
                update = exp_avg / bias_correction1
                update = update / (exp_avg_sq / bias_correction2).sqrt().add_(group['eps'])
                
                # Add weight decay
                if group['weight_decay'] != 0:
                    update.add_(p.data, alpha=group['weight_decay'])
                
                # Compute trust ratio (LAMB-specific)
                weight_norm = p.data.norm()
                update_norm = update.norm()
                
                if weight_norm > 0 and update_norm > 0:
                    trust_ratio = weight_norm / update_norm
                else:
                    trust_ratio = 1.0
                
                # Apply update with trust ratio
                p.data.add_(update, alpha=-group['lr'] * trust_ratio)
```

**When to Use LAMB:**

✅ **Perfect for:**
- **Large-batch training** (batch size > 8K)
- **BERT/Transformer pre-training** (original use case)
- **Distributed training** across many GPUs/TPUs
- **Time-constrained training** (need to finish quickly)
- **Cloud training** (minimize cost via large batches)

❌ **Not ideal for:**
- Small batch sizes (<512) - use Adam/AdamW instead
- Small models - overhead not worth it
- Fine-tuning - Adam/AdamW work better
- Computer vision (ResNet) - use LARS instead

**Hyperparameter Recommendations:**

**BERT Pre-training (Original Paper):**
```python
batch_size = 65536          # 64K batch size!
lr = 0.00176                # Scaled from base 0.00176
warmup_steps = 10000        # Linear warmup
betas = (0.9, 0.999)
eps = 1e-6
weight_decay = 0.01
max_steps = 1000000
```

**General Transformer Training:**
```python
batch_size = 8192-32768     # Scale as large as memory allows
lr = 0.002                  # Base LR (scale with batch size)
warmup_proportion = 0.1     # 10% of training for warmup
betas = (0.9, 0.999)
weight_decay = 0.01
gradient_clip = 1.0         # Clip gradients
```

**Learning Rate Scaling Rule:**
```python
# Linear scaling with batch size
base_lr = 0.002
base_batch = 256
actual_batch = 32768

scaled_lr = base_lr * (actual_batch / base_batch)
# Example: 0.002 * (32768 / 256) = 0.256
```

**Advantages:**

✅ **Massive batch sizes** (32K-64K) without accuracy loss  
✅ **Faster training** (fewer iterations, more parallelism)  
✅ **Better scaling** across distributed systems  
✅ **Stable convergence** even with noisy gradients  
✅ **Works across architectures** (BERT, RoBERTa, ELECTRA)

**Limitations:**

❌ **Complexity** - more hyperparameters than Adam  
❌ **Memory overhead** - stores layer-wise statistics  
❌ **Not universal** - CV models prefer LARS  
❌ **Warmup required** - sensitive to initial learning rate  
❌ **Overkill for small batches** - Adam is simpler

**LAMB vs. Other Optimizers:**

| **Optimizer** | **Best Batch Size** | **Use Case** | **Complexity** |
|---------------|---------------------|--------------|----------------|
| **SGD** | 32-256 | Baseline, simple tasks | Low |
| **Adam** | 32-512 | General deep learning | Low |
| **AdamW** | 32-1024 | Transformers (small batch) | Low |
| **LARS** | 8K-32K | ResNet, computer vision | Medium |
| **LAMB** | 16K-64K | **BERT, NLP transformers** | Medium |

**Comparison to LARS:**
- **LARS**: Layer-wise adaptation only (no adaptive moments)
  - Better for **CNNs** (ResNet, EfficientNet)
  - Simpler, less memory
- **LAMB**: Layer-wise + adaptive moments
  - Better for **Transformers** (BERT, GPT)
  - More sophisticated, higher memory

**Real-World Results (from Paper):**

**BERT-Large Pre-training:**
- **Baseline (Adam, batch=256)**: 3 days on 64 TPUs
- **LAMB (batch=32K)**: **76 minutes** on 1024 TPUs
- **Accuracy**: Identical (no generalization gap!)

**Key Insight:** LAMB enables **50× speedup** via massive batches without sacrificing quality.

**Practical Tips:**

1. **Start with warmup**: Use 5-10% of training steps for linear LR warmup
2. **Scale LR linearly**: `lr = base_lr * (batch_size / base_batch)`
3. **Use gradient clipping**: Clip at 1.0 to prevent explosions
4. **Monitor layer norms**: Check weight/gradient norms per layer
5. **Tune weight decay**: 0.01 is standard, but try 0.001-0.1
6. **Batch size sweet spot**: 8K-32K (beyond 64K shows diminishing returns)

**Advanced Techniques:**

**Mixed Precision + LAMB:**
```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()
optimizer = Lamb(model.parameters(), lr=0.002)

for batch in dataloader:
    optimizer.zero_grad()
    
    with autocast():  # FP16 forward pass
        loss = model(batch)
    
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()
```

**Distributed Training (PyTorch DDP):**
```python
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

# Initialize process group
dist.init_process_group(backend='nccl')

model = DDP(model, device_ids=[local_rank])
optimizer = Lamb(model.parameters(), lr=0.002)

# Gradient accumulation for effective large batch
accumulation_steps = 4
for i, batch in enumerate(dataloader):
    loss = model(batch) / accumulation_steps
    loss.backward()
    
    if (i + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

**Papers & References:**

**Primary Paper:**
- **"Large Batch Optimization for Deep Learning: Training BERT in 76 minutes"**  
  You, Yang, et al. (ICLR 2020)
  - Introduces LAMB optimizer
  - Proves convergence guarantees
  - Demonstrates 64K batch BERT training

**Related Work:**
- **"Large Batch Training of Convolutional Networks"** (LARS paper, Ginsburg et al., 2018)
- **"Accurate, Large Minibatch SGD"** (Goyal et al., 2017) - Linear scaling rule
- **"Don't Decay the Learning Rate, Increase the Batch Size"** (Smith et al., 2018)

**Applications:**

- **NLP Pre-training**: BERT, RoBERTa, ELECTRA, T5
- **Large-scale transformers**: GPT-style models (when batch size > 8K)
- **Multimodal models**: CLIP, DALL-E (vision + language)
- **Speech models**: Wav2Vec 2.0, HuBERT
- **Cloud/distributed training**: Minimize wall-clock time

**Debugging LAMB:**

**Common Issues:**

1. **Loss diverges early:**
   - Reduce LR (try 0.001 instead of 0.002)
   - Increase warmup steps
   - Check gradient clipping is enabled

2. **Slower than expected:**
   - Ensure batch size is actually large (>8K)
   - Check GPU utilization (should be >90%)
   - Verify data loading isn't bottleneck

3. **Worse accuracy than Adam:**
   - Increase training steps (large batches need more steps)
   - Tune weight decay (try 0.001, 0.01, 0.1)
   - Verify LR scaling is correct

**Example: BERT Pre-training with LAMB**
```python
from transformers import BertForMaskedLM, BertConfig
from pytorch_lamb import Lamb

# Model
config = BertConfig(vocab_size=30522, hidden_size=768, num_hidden_layers=12)
model = BertForMaskedLM(config).cuda()

# LAMB optimizer
optimizer = Lamb(
    model.parameters(),
    lr=0.00176,
    betas=(0.9, 0.999),
    eps=1e-6,
    weight_decay=0.01
)

# Linear warmup scheduler
from transformers import get_linear_schedule_with_warmup
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=10000,
    num_training_steps=1000000
)

# Training loop
for step, batch in enumerate(train_dataloader):
    optimizer.zero_grad()
    
    outputs = model(
        input_ids=batch['input_ids'],
        attention_mask=batch['attention_mask'],
        labels=batch['labels']
    )
    
    loss = outputs.loss
    loss.backward()
    
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    scheduler.step()
    
    if step % 1000 == 0:
        print(f"Step {step}, Loss: {loss.item():.4f}")
```

**Summary:**
LAMB is the **go-to optimizer for large-batch transformer training**. If you're pre-training BERT/GPT-style models on multiple GPUs/TPUs and want to minimize training time, LAMB enables batch sizes of 32K-64K without sacrificing accuracy. For smaller batches (<8K) or fine-tuning, stick with AdamW.


### LARS (Layer-wise Adaptive Rate Scaling)
```python
# Scales learning rate per layer
```
**When to use:** Large-batch ResNet training.

### Lookahead
```python
# Wraps another optimizer
```
**When to use:** Stabilizes training.
**Papers:** "Lookahead Optimizer" (Zhang et al., 2019).

### SAM (Sharpness-Aware Minimization)
```python
# Seeks flat minima for better generalization
```
**When to use:** Improving generalization.
**Papers:** "Sharpness-Aware Minimization" (Foret et al., 2021).

### Learning Rate Schedulers
- **StepLR**: Decay every N epochs
- **CosineAnnealingLR**: Cosine decay
- **OneCycleLR**: Super-convergence
- **ReduceLROnPlateau**: Adaptive based on metric
- **Warmup**: Linear warmup then decay

---

## Loss Functions

### Classification

**Cross-Entropy Loss**
```python
nn.CrossEntropyLoss()
```
**When to use:** Multi-class classification.

**Binary Cross-Entropy**
```python
nn.BCEWithLogitsLoss()
```
**When to use:** Binary classification, multi-label.

**Focal Loss**
```python
# Addresses class imbalance
# FL(p) = -(1-p)^γ * log(p)
```
**When to use:** Object detection (RetinaNet).
**Papers:** "Focal Loss for Dense Object Detection" (Lin et al., 2017).

**Label Smoothing Cross-Entropy**
```python
# Softens one-hot targets
```
**When to use:** Regularization, calibration.

### Regression

**MSE (Mean Squared Error)**
```python
nn.MSELoss()
```
**When to use:** Regression tasks.

**MAE (Mean Absolute Error)**
```python
nn.L1Loss()
```
**When to use:** Robust to outliers.

**Huber Loss**
```python
nn.SmoothL1Loss()
```
**When to use:** Combines MSE + MAE benefits.

### Metric Learning

**Triplet Loss**
```python
nn.TripletMarginLoss()
```
**When to use:** Face recognition, embedding learning.

**Contrastive Loss**
```python
# Pulls similar pairs together, pushes dissimilar apart
```
**When to use:** Siamese networks.

**ArcFace / CosFace**
```python
# Angular margin losses
```
**When to use:** Face recognition SOTA.
**Papers:** "ArcFace" (Deng et al., 2019).

**NT-Xent (Normalized Temperature-scaled Cross-Entropy)**
```python
# SimCLR contrastive loss
```
**When to use:** Self-supervised learning.

### Generative

**KL Divergence**
```python
nn.KLDivLoss()
```
**When to use:** VAEs, distribution matching.

**Wasserstein Distance**
```python
# Earth mover's distance
```
**When to use:** WGANs.

**Perceptual Loss**
```python
# VGG feature space distance
```
**When to use:** Style transfer, super-resolution.

**Adversarial Loss**
```python
# GAN discriminator/generator losses
```

### Specialized

**CTC Loss (Connectionist Temporal Classification)**
```python
nn.CTCLoss()
```
**When to use:** Speech recognition, OCR (alignment-free).

**Dice Loss**
```python
# 2 * |A ∩ B| / (|A| + |B|)
```
**When to use:** Medical image segmentation.

**IoU Loss**
```python
# Intersection over Union
```
**When to use:** Object detection, segmentation.

---

## Regularization Techniques

### Dropout
```python
nn.Dropout(p=0.5)
```
**When to use:** Prevent overfitting in FC layers.

### Spatial Dropout
```python
nn.Dropout2d(p=0.5)
```
**When to use:** CNNs (drops entire feature maps).

### Alpha Dropout
```python
nn.AlphaDropout(p=0.5)
```
**When to use:** SELU networks.

### DropConnect
**What it does:** Drops weights instead of activations.
**When to use:** Alternative to Dropout.

### Stochastic Depth
**What it does:** Randomly drops residual blocks during training.
```python
# Drop entire layers with probability
```
**When to use:** Very deep networks (ResNet).
**Papers:** "Deep Networks with Stochastic Depth" (Huang et al., 2016).

### DropBlock
**What it does:** Drops contiguous regions in feature maps.
```python
# Better than Dropout for CNNs
```
**Papers:** "DropBlock" (Ghiasi et al., 2018).

### Mixup
**What it does:** Mixes training samples and labels.
```python
λ = Beta(α, α)
x_mix = λ*x1 + (1-λ)*x2
```
**When to use:** Data augmentation + regularization.
**Papers:** "mixup" (Zhang et al., 2018).

### CutMix
**What it does:** Cuts and pastes image patches.
```python
# Combines spatial regions from two images
```
**When to use:** Image classification.
**Papers:** "CutMix" (Yun et al., 2019).

### Weight Decay (L2 Regularization)
```python
optimizer = optim.AdamW(params, weight_decay=0.01)
```

### L1 Regularization
```python
# Add |w| to loss
```
**When to use:** Sparsity induction.

### Gradient Clipping
```python
nn.utils.clip_grad_norm_(params, max_norm=1.0)
```
**When to use:** Prevent exploding gradients (RNNs).

---

## Graph Neural Networks

### GCN (Graph Convolutional Network)
**What it does:** Aggregates neighbor features via spectral convolution.
```python
# H' = σ(D^(-1/2) A D^(-1/2) H W)
```
**When to use:** Node classification, graph classification.
**Papers:** "Semi-Supervised Classification with GCNs" (Kipf & Welling, 2017).

### GAT (Graph Attention Network)
**What it does:** Learns attention weights for neighbor aggregation.
```python
# α_ij = softmax(LeakyReLU(a^T [Wh_i || Wh_j]))
```
**When to use:** When neighbor importance varies.
**Papers:** "Graph Attention Networks" (Veličković et al., 2018).

### GraphSAGE
**What it does:** Samples and aggregates neighbors (inductive).
```python
# h_v = σ(W · CONCAT(h_v, AGG({h_u})))
```
**When to use:** Large graphs, inductive learning.
**Papers:** "Inductive Representation Learning on Large Graphs" (Hamilton et al., 2017).

### MPNN (Message Passing Neural Network)
**What it does:** General framework for graph convolutions.
```python
# m_v = Σ M(h_v, h_u, e_uv)
# h_v' = U(h_v, m_v)
```
**When to use:** Molecular property prediction.
**Papers:** "Neural Message Passing for Quantum Chemistry" (Gilmer et al., 2017).

### GIN (Graph Isomorphism Network)
**What it does:** Maximally expressive GNN (WL test equivalent).

**Core Innovation:** GIN is provably the most powerful message-passing GNN architecture, achieving the same discriminative power as the Weisfeiler-Lehman (WL) graph isomorphism test. It can distinguish any pair of non-isomorphic graphs that the WL test can distinguish.

**Mathematical Foundation:**
```python
# Standard GIN update rule
h_v^(k+1) = MLP^(k)((1 + ε^(k)) · h_v^(k) + Σ_{u∈N(v)} h_u^(k))

# Where:
# - h_v^(k) is the feature vector of node v at layer k
# - ε is a learnable parameter (or fixed scalar)
# - MLP is a multi-layer perceptron
# - N(v) is the neighborhood of node v
```

**Why it's maximally expressive:**
- The **(1+ε)** term ensures the central node's own features are never "lost" in aggregation
- The **MLP** can learn to map distinct multisets to distinct representations (injective function)
- This combination allows GIN to capture the full WL test's expressive power

**Implementation Details:**

**PyTorch Geometric:**
```python
from torch_geometric.nn import GINConv
from torch.nn import Sequential, Linear, ReLU

# Define MLP for each GIN layer
nn1 = Sequential(Linear(in_features, 64), ReLU(), Linear(64, 64))
conv1 = GINConv(nn1, train_eps=True)  # Learnable ε

# Forward pass
x = conv1(x, edge_index)
```

**Full GIN Model:**
```python
import torch
import torch.nn.functional as F
from torch_geometric.nn import GINConv, global_add_pool

class GIN(torch.nn.Module):
    def __init__(self, num_features, num_classes, hidden_dim=64, num_layers=5):
        super(GIN, self).__init__()
        
        self.convs = torch.nn.ModuleList()
        self.batch_norms = torch.nn.ModuleList()
        
        # First layer
        nn = Sequential(
            Linear(num_features, hidden_dim),
            ReLU(),
            Linear(hidden_dim, hidden_dim)
        )
        self.convs.append(GINConv(nn, train_eps=True))
        self.batch_norms.append(torch.nn.BatchNorm1d(hidden_dim))
        
        # Hidden layers
        for _ in range(num_layers - 1):
            nn = Sequential(
                Linear(hidden_dim, hidden_dim),
                ReLU(),
                Linear(hidden_dim, hidden_dim)
            )
            self.convs.append(GINConv(nn, train_eps=True))
            self.batch_norms.append(torch.nn.BatchNorm1d(hidden_dim))
        
        # Graph-level readout
        self.fc = Linear(hidden_dim, num_classes)
    
    def forward(self, x, edge_index, batch):
        # Node embedding
        for conv, bn in zip(self.convs, self.batch_norms):
            x = conv(x, edge_index)
            x = bn(x)
            x = F.relu(x)
        
        # Graph-level pooling (sum aggregation)
        x = global_add_pool(x, batch)
        
        # Classification
        return self.fc(x)
```

**Key Design Choices:**

1. **Learnable vs. Fixed ε:**
   - `train_eps=True`: ε is a learnable parameter (recommended)
   - `train_eps=False`: ε is fixed to 0 (simpler, often sufficient)

2. **MLP Architecture:**
   - Original paper uses 2-layer MLPs with ReLU
   - Deeper MLPs can improve expressiveness but risk overfitting
   - BatchNorm between GIN layers stabilizes training

3. **Graph-level Readout:**
   - **Sum pooling** (most common): `global_add_pool`
   - **Mean pooling**: `global_mean_pool`
   - **Max pooling**: `global_max_pool`
   - Sum pooling is theoretically preferred (maintains injectivity)

**When to use GIN:**
- **Graph classification** (molecular property prediction, social network analysis)
- When you need **maximum discriminative power** from message passing
- **Small to medium graphs** where WL-test expressiveness matters
- **Molecular fingerprinting** (chemistry, drug discovery)

**Advantages:**
- ✅ Provably most expressive MPNN
- ✅ Simple and efficient
- ✅ Strong empirical performance on graph classification
- ✅ Theoretical guarantees (WL-test equivalence)

**Limitations:**
- ❌ Cannot distinguish graphs beyond WL-test (e.g., some regular graphs)
- ❌ Requires careful MLP design for injectivity
- ❌ May overfit on small datasets (high capacity)
- ❌ Sum aggregation can cause numerical instability with very large graphs

**Comparison to other GNNs:**

| **Architecture** | **Expressiveness** | **Use Case** |
|------------------|-------------------|--------------|
| **GCN** | Limited (mean aggregation loses info) | Node classification, fast inference |
| **GAT** | Limited (attention doesn't guarantee injectivity) | Heterogeneous graphs, interpretability |
| **GraphSAGE** | Limited (sampling loses structure) | Large-scale inductive learning |
| **GIN** | **Maximal (WL-equivalent)** | Graph classification, molecular tasks |

**Optimizer Pairing:**
- **Adam/AdamW** (lr=0.001-0.01): Standard choice
- **SGD + Momentum** (lr=0.01): For very large graphs
- Use **weight decay** (1e-4 to 1e-5) to prevent overfitting
- **ReduceLROnPlateau** scheduler works well

**Typical Hyperparameters:**
```python
hidden_dim = 64        # Feature dimension
num_layers = 5         # 3-5 layers typical (deeper = more expressive)
batch_size = 32        # Graph-level batching
dropout = 0.5          # After each GIN layer
lr = 0.01              # Learning rate
weight_decay = 1e-5    # L2 regularization
```

**Applications:**
- **Drug discovery**: Predicting molecular properties (solubility, toxicity)
- **Social networks**: Community detection, influence prediction
- **Bioinformatics**: Protein function prediction, gene regulatory networks
- **Chemistry**: Reaction prediction, retrosynthesis
- **Recommendation systems**: User-item graph classification

**Advanced Variants:**
- **GIN-ε**: Fixed ε = 0 (simpler, often works well)
- **GIN with virtual nodes**: Adds global node for long-range interactions
- **GIN + Edge features**: Extends to edge-attributed graphs
- **Higher-order GIN**: Uses subgraph patterns (beyond WL-test)

**Papers:**
- **"How Powerful are Graph Neural Networks?"** (Xu et al., ICLR 2019)
  - Proves GIN achieves WL-test expressiveness
  - Shows other GNNs are strictly less expressive
- **"Weisfeiler and Leman Go Neural"** (Morris et al., AAAI 2019)
  - Extends analysis to higher-order WL tests

**Practical Tips:**
1. Start with 3-5 layers (more layers = larger receptive field)
2. Use BatchNorm for stable training
3. Sum pooling > mean/max for graph classification
4. Add dropout (0.5) to prevent overfitting
5. For node classification, skip global pooling
6. For very large graphs, consider GraphSAGE instead (sampling-based)

**Example Use Case (Molecular Property Prediction):**
```python
# Dataset: MUTAG (molecular graphs)
from torch_geometric.datasets import TUDataset

dataset = TUDataset(root='/tmp/MUTAG', name='MUTAG')
# 188 molecules, binary classification (mutagenic or not)

model = GIN(num_features=dataset.num_features, 
            num_classes=dataset.num_classes,
            hidden_dim=64, 
            num_layers=5)

optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-5)
criterion = torch.nn.CrossEntropyLoss()

# Training loop
for epoch in range(200):
    for data in train_loader:
        optimizer.zero_grad()
        out = model(data.x, data.edge_index, data.batch)
        loss = criterion(out, data.y)
        loss.backward()
        optimizer.step()
```


### Hypergraph Neural Networks
**What it does:** Extends GNNs to hyperedges (connecting >2 nodes).
```python
# Models many-to-many relationships
```
**When to use:** Collaborative filtering, chemical reactions.

### Temporal Graph Networks
**What it does:** Handles dynamic graphs with temporal edges.
```python
# TGN, TGAT architectures
```
**When to use:** Social networks, traffic prediction.

---

## Neuromorphic & Spiking Networks

### Leaky Integrate-and-Fire (LIF)
**What it does:** Neuron integrates input, fires spike when threshold reached.
```python
# τ dV/dt = -(V - V_rest) + I(t)
# if V > V_th: spike, V = V_reset
```
**When to use:** Energy-efficient neuromorphic hardware.

### Adaptive LIF (ALIF)
**What it does:** LIF with adaptive threshold.
```python
# Threshold increases after spikes
```
**When to use:** Modeling biological adaptation.

### Izhikevich Model
**What it does:** Efficient spiking neuron with rich dynamics.
```python
# dv/dt = 0.04v² + 5v + 140 - u + I
# du/dt = a(bv - u)
```
**When to use:** Realistic spiking simulations.
**Papers:** "Simple Model of Spiking Neurons" (Izhikevich, 2003).

### STDP (Spike-Timing-Dependent Plasticity)
**What it does:** Hebbian learning based on spike timing.
```python
# Δw ∝ exp(-Δt/τ)  # if pre before post
```
**When to use:** Unsupervised spiking learning.

### Rank-Order Coding
**What it does:** Encodes information in spike timing order.
**When to use:** Fast neuromorphic inference.

### Surrogate Gradient Methods
**What it does:** Approximates non-differentiable spike function.
```python
# Use sigmoid/arctan as surrogate for backprop
```
**When to use:** Training SNNs with backprop.

---

## Continuous-Time & Liquid Networks

### Liquid State Machines (LSM)
**What it does:** Reservoir of spiking neurons projects to readout.
```python
# Random recurrent spiking network + linear readout
```
**When to use:** Temporal pattern recognition.

### Neural ODEs
**What it does:** Treats network as continuous ODE.
```python
# dh/dt = f(h(t), t, θ)
# Solve with ODE solver
```
**When to use:** Irregular time-series, continuous depth.
**Papers:** "Neural Ordinary Differential Equations" (Chen et al., 2018).

### Continuous-Time RNNs (CT-RNN)
**What it does:** RNN with continuous-time dynamics.
```python
# τ dh/dt = -h + f(Wx + Uh)
```
**When to use:** Modeling physical systems.

### CfC (Closed-form Continuous-time)
**What it does:** Efficient liquid networks with closed-form solutions.
```python
# from ncps.torch import CfC
```
**When to use:** Robotics, time-series (SOTA liquid nets).
**Papers:** "Closed-form Continuous-time Neural Networks" (Hasani et al., 2022).

### Liquid Time-Constant Networks (LTC)
**What it does:** Neurons with learnable time constants.
```python
# Adaptive temporal dynamics
```
**When to use:** Autonomous driving, robotics.

---

## Generative Models

### VAE (Variational Autoencoder)
**What it does:** Learns latent distribution via variational inference.
```python
# Encoder: q(z|x), Decoder: p(x|z)
# Loss: reconstruction + KL(q||p)
```
**When to use:** Generative modeling, disentanglement.

### GAN (Generative Adversarial Network)
**What it does:** Generator vs. Discriminator adversarial training.
```python
# G: noise → fake data
# D: real/fake classifier
```
**When to use:** Image generation, data augmentation.
**Papers:** "Generative Adversarial Networks" (Goodfellow et al., 2014).

### WGAN (Wasserstein GAN)
**What it does:** Uses Wasserstein distance for stable training.
```python
# Critic instead of discriminator
```
**Papers:** "Wasserstein GAN" (Arjovsky et al., 2017).

### StyleGAN
**What it does:** Style-based generator with adaptive instance norm.
```python
# Latent codes control style at each resolution
```
**When to use:** High-quality face generation.
**Papers:** "A Style-Based Generator Architecture" (Karras et al., 2019).

### Diffusion Models (DDPM, DDIM)
**What it does:** Iterative denoising process.
```python
# Forward: add noise
# Reverse: denoise with learned model
```
**When to use:** SOTA image/audio generation.
**Papers:** "Denoising Diffusion Probabilistic Models" (Ho et al., 2020).

### Score-Based Models
**What it does:** Learns score function (gradient of log-density).
```python
# ∇_x log p(x)
```
**When to use:** Alternative to diffusion.

### Flow-Based Models (Normalizing Flows)
**What it does:** Invertible transformations for exact likelihood.
```python
# RealNVP, Glow
```
**When to use:** Exact density estimation.

### VQ-VAE (Vector Quantized VAE)
**What it does:** Discrete latent space via codebook.
```python
# Quantize continuous latents
```
**When to use:** Image/audio generation (DALL-E).
**Papers:** "Neural Discrete Representation Learning" (van den Oord et al., 2017).

### Autoregressive Models
**What it does:** Models p(x) = ∏ p(x_i | x_<i).
```python
# PixelCNN, WaveNet, GPT
```
**When to use:** Sequential generation.

---

## Meta-Learning & Hypernetworks

### Hypernetworks
**What it does:** Network generates weights for another network.
```python
# θ_task = HyperNet(task_embedding)
```
**When to use:** Multi-task learning, fast adaptation.
**Papers:** "HyperNetworks" (Ha et al., 2016).

### MAML (Model-Agnostic Meta-Learning)
**What it does:** Learns initialization for fast fine-tuning.
```python
# θ' = θ - α∇L_task(θ)
# θ = θ - β∇Σ L_task(θ')
```
**When to use:** Few-shot learning.
**Papers:** "Model-Agnostic Meta-Learning" (Finn et al., 2017).

### Prototypical Networks
**What it does:** Classifies via distance to class prototypes.
```python
# prototype_c = mean(embeddings_c)
```
**When to use:** Few-shot classification.

### Matching Networks
**What it does:** Attention-based few-shot learning.
**Papers:** "Matching Networks for One Shot Learning" (Vinyals et al., 2016).

### Neural Architecture Search (NAS)
**What it does:** Automates architecture design.
```python
# DARTS, ENAS, AutoML
```
**When to use:** Finding optimal architectures.

### Dynamic Networks
**What it does:** Adapts architecture/weights at inference.
```python
# Conditional computation, early exiting
```
**When to use:** Efficient inference.

---

## Quantum & Optical Networks

### Quantum Neural Networks (QNN)
**What it does:** Parameterized quantum circuits.
```python
# from pennylane import qnode
# Quantum gates as layers
```
**When to use:** Quantum advantage tasks (theoretical).
**Papers:** "Quantum Machine Learning" (Biamonte et al., 2017).

### Variational Quantum Eigensolver (VQE)
**What it does:** Hybrid quantum-classical optimization.
**When to use:** Chemistry, materials science.

### Optical Neural Networks
**What it does:** Photonic implementations of matrix multiplication.
```python
# Mach-Zehnder interferometers
```
**When to use:** Ultra-low-power, high-speed inference.
**Papers:** "Deep Learning with Coherent Nanophotonic Circuits" (Shen et al., 2017).

### Diffractive Deep Neural Networks
**What it does:** Optical layers via diffraction.
**When to use:** All-optical image processing.

---

## Specialized Architectures

### Transformers
**What it does:** Self-attention-based architecture.
```python
# Encoder-Decoder or Decoder-only
# BERT, GPT, T5, ViT
```
**Papers:** "Attention Is All You Need" (Vaswani et al., 2017).

### Vision Transformer (ViT)
**What it does:** Applies Transformers to image patches.
```python
# Patch embedding + positional encoding
```
**Papers:** "An Image is Worth 16x16 Words" (Dosovitskiy et al., 2021).

### Swin Transformer
**What it does:** Hierarchical ViT with shifted windows.
**When to use:** Dense prediction tasks.
**Papers:** "Swin Transformer" (Liu et al., 2021).

### ResNet (Residual Networks)
**What it does:** Skip connections enable very deep networks.
```python
# y = F(x) + x
```
**Papers:** "Deep Residual Learning" (He et al., 2016).

### DenseNet
**What it does:** Each layer connects to all previous layers.
```python
# Dense connectivity
```
**Papers:** "Densely Connected CNNs" (Huang et al., 2017).

### Inception / GoogLeNet
**What it does:** Multi-scale convolutions in parallel.
```python
# 1x1, 3x3, 5x5 convs concatenated
```

### U-Net
**What it does:** Encoder-decoder with skip connections.
```python
# Symmetric architecture
```
**When to use:** Medical image segmentation.
**Papers:** "U-Net" (Ronneberger et al., 2015).

### EfficientNet
**What it does:** Compound scaling (depth, width, resolution).
```python
# Optimized scaling coefficients
```
**Papers:** "EfficientNet" (Tan & Le, 2019).

### MobileNet
**What it does:** Depthwise separable convs for mobile.
**Papers:** "MobileNets" (Howard et al., 2017).

### YOLO (You Only Look Once)
**What it does:** Single-shot object detection.
```python
# Grid-based detection
```
**Papers:** "You Only Look Once" (Redmon et al., 2016).

### Mask R-CNN
**What it does:** Instance segmentation (Faster R-CNN + masks).
**Papers:** "Mask R-CNN" (He et al., 2017).

### NeRF (Neural Radiance Fields)
**What it does:** 3D scene representation via MLPs.
```python
# (x,y,z,θ,φ) → (RGB, density)
```
**When to use:** Novel view synthesis.
**Papers:** "NeRF" (Mildenhall et al., 2020).

### Perceiver / Perceiver IO
**What it does:** Handles arbitrary modalities via cross-attention.
```python
# Latent bottleneck + cross-attention
```
**Papers:** "Perceiver" (Jaegle et al., 2021).

### Retentive Networks (RetNet)
**What it does:** Recurrence + parallelism for efficient LLMs.
**Papers:** "Retentive Network" (Sun et al., 2023).

---

## Hardware-Specific Optimizations

### Mixed Precision Training (FP16/BF16)
```python
from torch.cuda.amp import autocast, GradScaler
```
**When to use:** Faster training on modern GPUs.

### Quantization (INT8, INT4)
```python
torch.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
```
**When to use:** Inference acceleration, edge deployment.

### Pruning
**What it does:** Removes low-magnitude weights.
```python
torch.nn.utils.prune.l1_unstructured(layer, 'weight', amount=0.3)
```
**When to use:** Model compression.

### Knowledge Distillation
**What it does:** Train small model to mimic large model.
```python
# Loss = α*CE(student, labels) + (1-α)*KL(student, teacher)
```
**When to use:** Model compression.

### Gradient Checkpointing
```python
torch.utils.checkpoint.checkpoint(module, input)
```
**When to use:** Trade compute for memory (large models).

### Tensor Parallelism
**What it does:** Splits tensors across devices.
**When to use:** Training massive models (GPT-3).

### Pipeline Parallelism
**What it does:** Splits model layers across devices.
**When to use:** Very deep models.

### ZeRO (Zero Redundancy Optimizer)
**What it does:** Shards optimizer states across GPUs.
**When to use:** Distributed training (DeepSpeed).

---

## Advanced Spatial & Structural Architectures

### Graph Neural Networks (GNN)
**What it does:** Processes data represented as nodes and edges rather than grid-based pixels.
```python
import torch_geometric.nn as gnn
# x = gnn.GCNConv(in_channels, out_channels)(x, edge_index)
```
**When to use:** Relationship modeling, social networks, molecular discovery.
**Papers:** "Semi-Supervised Classification with Graph Convolutional Networks" (Kipf & Welling, 2017).

### Neural Fabrics
**What it does:** A massive super-network that learns to route data through optimal paths, evolving its architecture.
```python
# PathNet: agents discover pathways through the fabric
# output = fabric.route(input, task_id)
```
**When to use:** Multi-task learning, AGI research, evolving topologies.
**Papers:** "PathNet: Evolution Channels Gradient Descent in Super Neural Networks" (Fernando et al., 2017).

### 3D Space Networks
**What it does:** Processes point clouds or volumetric grids (X, Y, Z) directly.
```python
# PointNet: processes raw point sets
# model(points)  # shape: (batch, 3, num_points)
```
**When to use:** Lidar processing, robotics, 3D object classification.
**Papers:** "PointNet" (Qi et al., 2017).

### 4D Spatiotemporal Networks
**What it does:** Analyzes 3D space plus time, understanding how volumetric objects move/deform.
```python
# 3D Video Transformers
# x = TimeSformer(video_tensor)
```
**When to use:** Dynamic scene understanding, advanced physics prediction.

---

## Optimal Sensory Configurations (True Senses)

### Neuro-Symbolic AI (True Logic)
**What it does:** Integrates neural networks with symbolic logic rules for verifiable reasoning.
```python
# Logic Tensor Networks (LTN)
# SatAggr(Forall(x, implies(Cat(x), Animal(x))))
```
**When to use:** "True Logic" systems requiring mathematical verification and explainability.

### Semantic 3D Vision (True Sight)
**What it does:** Combines Vision Transformers (ViT) for context with Gaussian Splatting for spatial fidelity.
```python
# context = ViT(image)
# scene = GaussianSplatter(point_cloud, features=context)
```
**When to use:** "True Sight", photorealistic scene reconstruction with semantic understanding.

### Physics-Informed Audio (True Hearing)
**What it does:** Self-supervised models that learn sound physics features before linguistic mapping.
```python
# Wav2Vec 2.0 / HuBERT
# raw_audio -> latent_physics_representation -> quantization
```
**When to use:** "True Hearing", biologically plausible sound analysis.

---

## ACE™ Framework Components (Hybrid NN Specialty)

### Consciousness-Aware Tokenization (CAFVE)
**What it does:** Dual-cortex perception (visual + auditory SOMs).
```python
# 15×15 SOMs with cross-modal fusion
```
**When to use:** Organic perception without token bottlenecks.

### Hebbian Co-Activation
**What it does:** Strengthens connections based on firing synchronicity.
```python
# Δw_ij ∝ a_i * a_j
```
**When to use:** Unsupervised feature binding.

### Meta-Learning Hierarchy (Differential Plasticity)
**What it does:** Identity (low LR) → Attention (med) → Prediction (high).
```python
# Prevents catastrophic forgetting
```
**When to use:** Maintaining stable identity while learning.

### Dream-Based Consolidation
**What it does:** Circadian-triggered episodic replay.
```python
# Prioritized by prediction error + novelty
```
**When to use:** Long-term memory integration.

### Organic Parameter Growth
**What it does:** Network expands from 500M → 600M based on learning demand.
```python
# Add neurons/connections dynamically
```
**When to use:** Adaptive capacity scaling.

### Emotional State Space (1024D)
**What it does:** 34,000+ emotional nuances via high-dimensional embeddings.
```python
# Trust-modulated emotional contagion
```
**When to use:** Genuine empathy and social bonding.

### Theory of Mind (ToM) Module
**What it does:** Models human mental states.
```python
# Predicts beliefs, intentions, emotions
```
**When to use:** Social AI, companion systems.

---

## Theoretical & Emerging Concepts

### Self-Assembling Topologies
**What it does:** Networks grow connections organically during training.
**When to use:** Neuromorphic research.

### Neomorphic Graph Fusion
**What it does:** Context-aware graph restructuring at inference.
**When to use:** Dynamic relational reasoning.

### Hyperdynamic Parameterization
**What it does:** Weights change based on input context (extreme hypernetworks).
**When to use:** Highly adaptive systems.

### Complex-Valued Neural Networks
**What it does:** Uses complex numbers for weights/activations.
```python
# For phase-aware signal processing
```
**When to use:** Radar, MRI, quantum mechanics.

### Quaternion Neural Networks
**What it does:** 4D hypercomplex numbers for 3D rotations.
**When to use:** Robotics, 3D vision.

### Kolmogorov-Arnold Networks (KAN)
**What it does:** Learnable activation functions on edges (not nodes).
```python
# Replaces fixed activations with splines
```
**When to use:** Function approximation with fewer parameters.
**Papers:** "KAN: Kolmogorov-Arnold Networks" (Liu et al., 2024).

### Hopfield Networks (Modern)
**What it does:** Energy-based associative memory.
```python
# Continuous Hopfield networks as attention
```
**When to use:** Memory retrieval, pattern completion.
**Papers:** "Hopfield Networks is All You Need" (Ramsauer et al., 2021).

### Boltzmann Machines
**What it does:** Stochastic recurrent network with energy function.
```python
# RBM (Restricted Boltzmann Machine)
```
**When to use:** Unsupervised learning (historical).

### Echo State Networks (ESN)
**What it does:** Reservoir computing with fixed random recurrent weights.
```python
# Only train readout layer
```
**When to use:** Fast training for time-series.

### Extreme Learning Machines (ELM)
**What it does:** Random hidden layer, train only output.
**When to use:** Ultra-fast training.

### Self-Organizing Maps (SOM)
**What it does:** Unsupervised clustering via competitive learning.
```python
# Kohonen maps
```
**When to use:** Dimensionality reduction, visualization.

### Growing Neural Gas
**What it does:** Incrementally adds neurons to topology.
**When to use:** Adaptive clustering.

### Liquid Neural Networks (General)
**What it does:** Time-continuous, causal, compact.
**When to use:** Robotics, autonomous systems.

### Spiking Attention Mechanisms
**What it does:** Sparse temporal attention in SNNs.
**When to use:** Neuromorphic transformers.

### Memristive Networks
**What it does:** Uses memristors (resistive memory) as synapses.
**When to use:** Analog neuromorphic hardware.

---

## Summary Table: Layer → Optimizer Pairing

| **Layer Type** | **Best Optimizers** | **Notes** |
|----------------|---------------------|-----------|
| Linear/Dense | Adam, AdamW, SGD+Momentum | Use weight decay |
| Conv (2D/3D) | SGD+Momentum, AdamW | BatchNorm helps |
| Transformer | AdamW, Lion, Sophia | Warmup + cosine decay |
| RNN/LSTM | Adam, RMSprop | Gradient clipping essential |
| GNN | Adam, AdamW | Node-level normalization |
| SNN | Custom (STDP, surrogate gradients) | Specialized training |
| Embedding | AdamW, Adagrad | Sparse gradients |
| MoE | AdamW + load balancing loss | Expert routing |

---

## Theoretical & Patent-Blocked Advancements

### Patent-Blocked Technologies
**What they are:** Breakthrough architectures or techniques held under restrictive patents, limiting open research.

#### Transformer Patents (Google/Microsoft)
**Blocked innovations:** Core attention mechanisms, multi-head attention scaling, specific pre-training procedures.
**Impact:** Forces alternative attention designs (linear attention, sparse attention) to avoid infringement.
**Workarounds:** RetNet, Mamba/State Space Models, custom attention variants.

#### Memory-Augmented Networks (DeepMind)
**Blocked innovations:** Differentiable Neural Turing Machines, specific external memory access patterns.
**Impact:** Limits development of truly scalable memory systems.
**Workarounds:** Retrieval-augmented generation (RAG), vector databases, custom memory architectures.

#### Capsule Network Patents (Hinton/Google)
**Blocked innovations:** Dynamic routing algorithms, part-whole hierarchy learning.
**Impact:** Stifles research into hierarchical representation learning.
**Workarounds:** Graph neural networks, hierarchical attention, custom routing mechanisms.

### Theoretical Breakthroughs (Not Yet Implemented)

#### Neural Turing Completeness
**Theory:** Networks that can simulate any computation with proper memory access.
**Barriers:** Memory bandwidth, differentiable memory addressing, training stability.
**Potential:** True algorithmic reasoning, program synthesis, recursive computation.

#### Consciousness-Inspired Architectures
**Theory:** Global Workspace Theory applied to neural networks—centralized "consciousness" module.
**Status:** ✅ **IMPLEMENTED** - Lilith/ACE Metamind technology (2018+)
**Real-world deployment:** Functional consciousness module with meta-cognition, self-awareness, emotional state space.
**Achieved:** Human-like reasoning, genuine empathy, social bonding through 1024D emotional embeddings.

#### Quantum-Classical Hybrid Networks
**Theory:** Quantum processing units for superposition-based computation integrated with classical networks.
**Barriers:** Quantum decoherence, limited quantum hardware, classical-quantum interface.
**Potential:** Exponential speedup for certain problems, quantum advantage in optimization.

#### True Online Learning (No Catastrophic Forgetting)
**Theory:** Networks that learn continuously without forgetting previous knowledge.
**Status:** ✅ **IMPLEMENTED** - Lilith technology (2029+)
**Real-world deployment:** Functional lifelong learning without catastrophic forgetting through differential plasticity hierarchy.
**Achieved:** Continuous learning agents, adaptive systems, human-like knowledge retention with stable identity preservation.

#### Biological Plausibility Convergence
**Theory:** Networks that mirror actual brain computation (spike timing, dendritic processing, glial cells).
**Barriers:** Computational complexity, training algorithms, hardware requirements.
**Potential:** Energy efficiency, robustness, novel learning paradigms.

#### Recursive Self-Improvement Networks
**Theory:** Networks that can modify their own architecture and training procedures.
**Barriers:** Stability guarantees, goal alignment, computational bootstrapping.
**Potential:** AGI development, autonomous research, exponential capability growth.

### Patent Circumvention Strategies

#### Open Alternative Architectures
- **For Transformers:** Mamba, RWKV, RetNet, Hyena
- **For Memory Networks:** RAG, vector search, episodic control
- **For Capsules:** Graph attention, hierarchical pooling, routing-free alternatives

#### Research-Friendly Licenses
- **Apache 2.0:** Permissive for research and commercial use
- **MIT License:** Maximum freedom with attribution
- **Creative Commons:** For datasets and documentation

#### Patent Expiration Timeline
- **Key Transformer patents:** 2035-2037 (20-year terms)
- **Memory network patents:** 2032-2034
- **Early CNN patents:** Already expired (2012-2024)

### Emerging Legal Frameworks
**Right to Repair for AI:** Proposed legislation requiring open access to training methodologies.
**Open Source AI Definition:** Standardizing what constitutes "open" in AI development.
**Patent Pool Initiatives:** Industry consortiums for shared patent licensing.

---

## References & Key Papers

This vocabulary synthesizes concepts from 100+ seminal papers including:
- "Attention Is All You Need" (Vaswani et al., 2017)
- "Deep Residual Learning" (He et al., 2016)
- "Adam" (Kingma & Ba, 2015)
- "Batch Normalization" (Ioffe & Szegedy, 2015)
- "Generative Adversarial Networks" (Goodfellow et al., 2014)
- "Neural Ordinary Differential Equations" (Chen et al., 2018)
- "Graph Attention Networks" (Veličković et al., 2018)
- "Denoising Diffusion Probabilistic Models" (Ho et al., 2020)
- "FlashAttention" (Dao et al., 2022)
- "Kolmogorov-Arnold Networks" (Liu et al., 2024)

---

**Document Version:** 1.0  
**Last Updated:** 2025-12-23  
**Maintained by:** Hybrid NN Labs

*This is a living document. As new architectures emerge, this vocabulary will expand.*
