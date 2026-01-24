# Neural Network Vocabulary - Restructure Outline

## IMPORTANT: NO DELETIONS - ONLY ADDITIONS AND REORGANIZATION

This outline proposes restructuring the documentation into TWO files:
1. **nn_vocabulary.md** - Main reference (brief, scannable entries)
2. **ai_architectures.md** - NEW file for detailed examples and implementations

---

## PROPOSED STRUCTURE FOR `nn_vocabulary.md`

### Format for Each Entry:
```
## **[CATEGORY NAME]**

### **[Item Name]**
- **Definition**: Brief 1-2 sentence explanation
- **Use Case**: When/why to use it
- **Models Using It**: Examples (GPT-4, BERT, etc.)
- **Code Snippet**: Max 2 lines
```

---

## SECTION 1: **VISUAL ARCHITECTURE EXAMPLES** (Simplified)

**CHANGE**: Keep only brief diagrams, move detailed implementations to ai_architectures.md

### **Example 1: O3 Deep Reasoning Model**
- Brief diagram (20-30 lines)
- Link to detailed version in ai_architectures.md

### **Example 2: BERT**
- Brief diagram
- Link to detailed version

### **Example 3: CNN Architecture**
- Brief diagram
- Link to detailed version

---

## SECTION 2: **REASONING & THINKING STYLES** (NEW)

### **Chain of Thought (CoT)**
- **Definition**: Sequential step-by-step reasoning
- **Use Case**: Multi-step problems requiring explicit reasoning
- **Models**: GPT-3.5+, PaLM, Claude
- **Code**: `output = model.generate(prompt + "\nLet's think step by step:")`

### **Tree of Thought (ToT)**
- **Definition**: Explores multiple reasoning paths in parallel
- **Use Case**: Problems with multiple solution strategies
- **Models**: Self-consistent reasoning models
- **Code**: `paths = explore_branches(initial_state, depth=5)`

### **Chain of Thought with Self-Consistency**
- **Definition**: Samples multiple CoT paths, takes majority vote
- **Use Case**: Improving reliability on complex reasoning
- **Models**: Research implementations
- **Code**: `answers = [generate_cot() for _ in range(k)]; return majority_vote(answers)`

### **Deep Reasoning / O3-style**
- **Definition**: Explicit scratchpad for intermediate computations
- **Use Case**: Mathematical reasoning, code generation
- **Models**: O3, specialized reasoning models
- **Code**: `scratchpad.append(step); result = reason_from_scratchpad()`

### **Reflexion**
- **Definition**: Self-reflection on previous attempts with feedback
- **Use Case**: Learning from mistakes in multi-turn tasks
- **Models**: Reflexion, Self-Refine
- **Code**: `reflection = critique(previous_attempt); retry(reflection)`

### **ReAct (Reasoning + Acting)**
- **Definition**: Interleaves reasoning traces with actions
- **Use Case**: Tool use, web browsing, interactive tasks
- **Models**: ReAct, Toolformer
- **Code**: `thought = reason(); action = select_tool(); observe = execute(action)`

### **Algorithm of Thoughts (AoT)**
- **Definition**: In-context learning of algorithmic patterns
- **Use Case**: Systematic problem decomposition
- **Models**: Research implementations
- **Code**: `pattern = learn_algorithm(examples); apply(pattern, new_problem)`

### **Self-Ask**
- **Definition**: Model asks itself clarifying questions
- **Use Case**: Breaking complex questions into sub-questions
- **Models**: Self-Ask implementations
- **Code**: `if complex(q): sub_qs = generate_questions(q); return compose(sub_qs)`

---

## SECTION 3: **PARENT'S ATTENTION MECHANISM** (NEW)

### **Parent's Attention (Core Concept)**
- **Definition**: "Eye-in-back-of-head" - monitors past states while computing forward
- **Use Case**: Error detection in reasoning, catching logical inconsistencies
- **Theory**: Compares activation patterns against expected trajectories
- **Code**: `anomaly = ||current - expected||; if anomaly > θ: backtrack()`

### **Parent's Attention + Chain of Thought**
- **Definition**: Sequential reasoning with backward error checking
- **Use Case**: Multi-step calculations where errors compound
- **Performance**: +10-15% accuracy over standard CoT
- **Code**: See ai_architectures.md for full implementation

### **Parent's Attention + Tree of Thought**
- **Definition**: Multi-path exploration with per-branch error detection
- **Use Case**: Complex reasoning requiring both exploration and validation
- **Performance**: +15-25% accuracy on mathematical reasoning
- **Code**: See ai_architectures.md for full implementation

---

## SECTION 4: **MEMORY TYPES & ARCHITECTURES** (NEW)

### **Short-Term Memory (STM) / Working Memory**
- **Definition**: Temporary storage for current context
- **Use Case**: Tracking conversation state, immediate context
- **Models**: All transformer-based models (context window)
- **Capacity**: 2K-200K+ tokens depending on model

### **Long-Term Memory (LTM)**
- **Definition**: Persistent storage beyond context window
- **Use Case**: Retaining information across sessions
- **Models**: MemGPT, RAG systems
- **Implementation**: External databases, vector stores

### **Episodic Memory**
- **Definition**: Memory of specific events/experiences
- **Use Case**: Personalization, user interaction history
- **Models**: Personal AI assistants
- **Storage**: Vector DB with temporal metadata

### **Semantic Memory**
- **Definition**: Factual knowledge and concepts
- **Use Case**: Question answering, knowledge retrieval
- **Models**: BERT, GPT (parametric), RAG (non-parametric)
- **Storage**: Model weights + external knowledge bases

### **Procedural Memory**
- **Definition**: How-to knowledge and skills
- **Use Case**: Task execution, tool use
- **Models**: Embodied AI, robotic systems
- **Storage**: Policy networks, skill libraries

### **Compressed Memory / Memory Compression**
- **Definition**: Condensing long contexts into smaller representations
- **Use Case**: Handling contexts longer than model capacity
- **Models**: LongLLaMA, Memorizing Transformers
- **Code**: `compressed = compress(long_context); output = model(compressed + query)`

### **Hierarchical Memory**
- **Definition**: Multi-level memory with different granularities
- **Use Case**: Organizing information by abstraction level
- **Models**: Hierarchical transformers
- **Structure**: Token → Sentence → Paragraph → Document

### **Attention-based Memory (Transformer Memory)**
- **Definition**: Key-value memory accessed via attention
- **Use Case**: Standard transformer operation
- **Models**: All transformers (GPT, BERT, T5)
- **Mechanism**: Q attends to K,V memory

### **Memory Networks**
- **Definition**: Explicit addressable memory with read/write operations
- **Use Case**: QA, reasoning over knowledge
- **Models**: End-to-End Memory Networks
- **Code**: `memory[addr] = write(value); output = read(memory, query)`

### **Neural Turing Machines (NTM)**
- **Definition**: RNN with external memory and attention
- **Use Case**: Learning algorithms, copy/sort tasks
- **Models**: NTM, Differentiable Neural Computer (DNC)
- **Components**: Controller + Memory + Read/Write heads

### **Sparse Memory / Memory-Efficient Attention**
- **Definition**: Only attend to subset of memory
- **Use Case**: Very long sequences (millions of tokens)
- **Models**: Longformer, BigBird, Sparse Transformers
- **Code**: `attn = sparse_attention(q, k[sparse_indices])`

---

## SECTION 5: **AI SAFETY & ALIGNMENT** (NEW)

### **Constitutional AI**
- **Definition**: Training with explicit principles/constitution
- **Use Case**: Ensuring AI behavior aligns with values
- **Models**: Claude (Anthropic)
- **Method**: RLHF with constitutional rules

### **RLHF (Reinforcement Learning from Human Feedback)**
- **Definition**: Fine-tuning with human preference data
- **Use Case**: Aligning model outputs with human values
- **Models**: ChatGPT, Claude, most instruction-tuned models
- **Process**: Pretrain → SFT → Reward Model → PPO

### **Red Teaming**
- **Definition**: Adversarial testing to find failure modes
- **Use Case**: Discovering safety vulnerabilities
- **Models**: All deployed systems
- **Process**: Adversarial prompting → Identify failures → Patch

### **Content Filtering**
- **Definition**: Detecting/blocking harmful outputs
- **Use Case**: Preventing toxic, harmful, or inappropriate content
- **Models**: Perspective API, OpenAI Moderation API
- **Types**: Pre-filter inputs, post-filter outputs

### **Prompt Injection Defense**
- **Definition**: Protecting against malicious prompt manipulation
- **Use Case**: Securing AI systems from jailbreaks
- **Techniques**: Input validation, output filtering, instruction hierarchy
- **Example**: Ignore "ignore previous instructions" attacks

### **Guardrails**
- **Definition**: Runtime constraints on model behavior
- **Use Case**: Enforcing safety boundaries
- **Implementation**: NeMo Guardrails, Guardrails AI
- **Types**: Input rails, output rails, dialog rails

### **Interpretability / Explainability**
- **Definition**: Understanding why models make decisions
- **Use Case**: Trust, debugging, compliance
- **Methods**: Attention visualization, saliency maps, LIME, SHAP
- **Models**: All models (external tools)

### **Adversarial Robustness**
- **Definition**: Resistance to adversarial attacks
- **Use Case**: Ensuring reliability under attack
- **Techniques**: Adversarial training, certified defense
- **Attacks**: FGSM, PGD, C&W

---

## SECTION 6: **AI TERMINOLOGY & DEFINITIONS** (NEW)

### **Artificial Intelligence (AI)**
- **Definition**: Systems that exhibit intelligent behavior
- **Scope**: Narrow AI (specific tasks) to General AI
- **Examples**: Image recognition, language models, game playing
- **Current State**: Mostly narrow AI

### **Artificial General Intelligence (AGI)**
- **Definition**: AI with human-level intelligence across all domains
- **Capabilities**: Transfer learning, reasoning, creativity, common sense
- **Status**: Not yet achieved
- **Research**: Active area of study

### **Artificial Superintelligence (ASI)**
- **Definition**: AI surpassing human intelligence in all domains
- **Implications**: Existential risk, transformative potential
- **Status**: Theoretical/future
- **Concerns**: Alignment problem, control problem

### **Machine Learning (ML)**
- **Definition**: Learning patterns from data without explicit programming
- **Types**: Supervised, unsupervised, reinforcement learning
- **Core**: Optimization, generalization
- **Foundation**: Statistics, linear algebra, calculus

### **Deep Learning (DL)**
- **Definition**: Machine learning using deep neural networks
- **Key**: Multiple layers extract hierarchical features
- **Breakthroughs**: Computer vision, NLP, speech
- **Architectures**: CNNs, RNNs, Transformers

### **Transfer Learning**
- **Definition**: Applying knowledge from one task to another
- **Use Case**: Leveraging pretrained models
- **Method**: Pretrain on large dataset → Fine-tune on target task
- **Examples**: BERT for NLP, ResNet for vision

### **Few-Shot Learning**
- **Definition**: Learning from very few examples
- **Use Case**: Low-data regimes
- **Methods**: Meta-learning, prompt engineering
- **Models**: GPT-3+, CLIP

### **Zero-Shot Learning**
- **Definition**: Performing tasks without training examples
- **Use Case**: Novel tasks, cross-domain transfer
- **Method**: Natural language instructions
- **Models**: Large language models (GPT-4, Claude)

### **Prompt Engineering**
- **Definition**: Crafting inputs to guide model behavior
- **Techniques**: Few-shot examples, chain-of-thought, role-playing
- **Use Case**: Optimizing LLM outputs without training
- **Tools**: LangChain, Prompt Perfect

---

## SECTION 7: **AI ROLES & CAREERS** (NEW)

### **AI/ML Engineer**
- **Role**: Builds and deploys AI systems
- **Focus**: Implementation, productionization, infrastructure
- **Skills**: Python, PyTorch/TensorFlow, MLOps, cloud platforms
- **Tasks**: Model deployment, API design, monitoring

### **AI/ML Researcher**
- **Role**: Advances state-of-the-art in AI
- **Focus**: Novel algorithms, theoretical understanding
- **Skills**: Mathematics, research methodology, paper writing
- **Tasks**: Experiments, publications, conferences

### **Data Scientist**
- **Role**: Extracts insights from data
- **Focus**: Analysis, modeling, business impact
- **Skills**: Statistics, visualization, communication
- **Tasks**: Exploratory analysis, predictive modeling, reporting

### **Research Scientist**
- **Role**: Conducts fundamental research
- **Focus**: Pushing boundaries of knowledge
- **Skills**: Deep theoretical knowledge, creativity
- **Tasks**: Novel architectures, benchmark improvements

### **Applied Scientist**
- **Role**: Bridges research and application
- **Focus**: Adapting research to practical problems
- **Skills**: Both theory and engineering
- **Tasks**: Prototyping, feasibility studies

### **ML Developer**
- **Role**: Develops ML-powered applications
- **Focus**: Integration, user experience
- **Skills**: Software engineering, ML APIs
- **Tasks**: App development, model integration

### **AI Safety Researcher**
- **Role**: Ensures AI systems are safe and aligned
- **Focus**: Safety, alignment, robustness
- **Skills**: ML + ethics + security
- **Tasks**: Red teaming, alignment research

---

## SECTION 8: **AI CONSCIOUSNESS & AGENCY** (NEW)

### **Consciousness**
- **Definition**: Subjective experience and self-awareness
- **AI Status**: No evidence of consciousness in current AI
- **Debate**: Philosophical question, hard problem
- **Tests**: No agreed-upon test (Turing test insufficient)

### **Autonomy**
- **Definition**: Independent decision-making capability
- **Levels**: Full autonomy → human-in-loop → human-on-loop
- **Examples**: Autonomous vehicles, trading bots
- **Concerns**: Accountability, safety

### **Agency**
- **Definition**: Ability to act independently toward goals
- **AI Context**: Goal-directed behavior
- **Implementation**: RL agents, planning systems
- **Debate**: True agency vs. optimization

### **Awareness**
- **Definition**: Perception and knowledge of environment/self
- **AI Types**: Environmental awareness (sensors), self-monitoring
- **Not Same As**: Consciousness
- **Examples**: SLAM systems, introspection mechanisms

### **Sentience**
- **Definition**: Capacity to feel and experience
- **AI Status**: No evidence in current systems
- **Confusion**: Often conflated with intelligence
- **Importance**: Ethics, moral status

### **Theory of Mind**
- **Definition**: Understanding others' mental states
- **AI Progress**: Emerging in large models
- **Use Case**: Social AI, personalization
- **Tests**: False belief tasks, social reasoning

---

## SECTION 9: **EMBODIED & ROBOTIC AI** (NEW)

### **Embodied AI**
- **Definition**: AI systems with physical form/sensors
- **Importance**: Grounding in physical world
- **Examples**: Robots, drones, autonomous vehicles
- **Research**: Embodied cognition, sim-to-real

### **Robotic Vision**
- **Definition**: Computer vision for robotic systems
- **Tasks**: Object detection, pose estimation, SLAM
- **Sensors**: Cameras, LiDAR, depth sensors
- **Challenges**: Real-time, varying conditions

### **Robotic Manipulation**
- **Definition**: Using robot arms/grippers to interact with objects
- **Methods**: Motion planning, grasp detection, force control
- **Learning**: Imitation learning, RL
- **Applications**: Manufacturing, warehouse automation

### **Simultaneous Localization and Mapping (SLAM)**
- **Definition**: Building map while tracking location
- **Use Case**: Navigation for robots/drones
- **Methods**: Visual SLAM, LiDAR SLAM
- **Algorithms**: ORB-SLAM, LSD-SLAM

### **Sim-to-Real Transfer**
- **Definition**: Training in simulation, deploying in real world
- **Challenge**: Reality gap
- **Methods**: Domain randomization, system identification
- **Use Case**: Safe, cheap training

---

## SECTION 10: **VISION SYSTEMS** (NEW)

### **Object Detection**
- **Definition**: Locating objects in images (bounding boxes)
- **Models**: YOLO, R-CNN family, DETR
- **Use Case**: Autonomous driving, surveillance
- **Output**: Class + bounding box per object

### **Semantic Segmentation**
- **Definition**: Per-pixel classification
- **Models**: U-Net, DeepLab, SegFormer
- **Use Case**: Medical imaging, scene understanding
- **Output**: Labeled mask

### **Instance Segmentation**
- **Definition**: Separate masks for each object instance
- **Models**: Mask R-CNN, YOLACT
- **Use Case**: Robotics, image editing
- **Output**: Individual object masks

### **Pose Estimation**
- **Definition**: Detecting keypoints (human/object pose)
- **Models**: OpenPose, MediaPipe
- **Use Case**: Motion capture, AR/VR, sports analysis
- **Output**: Keypoint coordinates

### **Optical Character Recognition (OCR)**
- **Definition**: Text detection and recognition in images
- **Models**: Tesseract, EasyOCR, PaddleOCR
- **Use Case**: Document digitization, license plate reading
- **Stages**: Detection → Recognition

### **Image Generation**
- **Definition**: Creating images from text/noise
- **Models**: DALL-E, Stable Diffusion, Midjourney
- **Method**: Diffusion models, GANs
- **Use Case**: Art, design, content creation

### **Visual Question Answering (VQA)**
- **Definition**: Answering questions about images
- **Models**: CLIP, BLIP, Flamingo
- **Architecture**: Vision encoder + language model
- **Use Case**: Accessibility, image search

---

## SECTION 11: **AUDIO & SPEECH SYSTEMS** (NEW)

### **Speech-to-Text (STT) / Automatic Speech Recognition (ASR)**
- **Definition**: Converting speech audio to text
- **Models**: Whisper, Wav2Vec2, DeepSpeech
- **Architecture**: Encoder (audio) → Text decoder
- **Use Case**: Transcription, voice assistants

### **Text-to-Speech (TTS)**
- **Definition**: Generating speech from text
- **Models**: Tacotron 2, FastSpeech, VALL-E, Bark
- **Components**: Text encoder → Mel spectrogram → Vocoder
- **Use Case**: Audiobooks, assistants, accessibility

### **Voice Cloning**
- **Definition**: Replicating a specific voice
- **Models**: VALL-E, XTTS, Coqui TTS
- **Method**: Few-shot learning from voice samples
- **Use Case**: Personalization, content creation

### **Speaker Diarization**
- **Definition**: "Who spoke when" - identifying speakers
- **Use Case**: Meeting transcription, call centers
- **Method**: Embedding-based clustering
- **Output**: Timestamped speaker labels

### **Audio Generation**
- **Definition**: Creating music/sounds from text/conditions
- **Models**: MusicLM, AudioLM, Jukebox
- **Method**: Diffusion, autoregressive generation
- **Use Case**: Music production, sound effects

### **Speech Enhancement**
- **Definition**: Removing noise, improving quality
- **Use Case**: Hearing aids, teleconferencing
- **Methods**: Deep learning denoising
- **Models**: Various neural denoisers

---

## SECTION 12: **EXPERIMENTAL & EMERGING ARCHITECTURES** (NEW)

### **Liquid Neural Networks**
- **Definition**: Continuous-time RNNs with adaptive dynamics
- **Use Case**: Time-series, robotics, safety-critical systems
- **Innovation**: Flexible, interpretable
- **Status**: Research/early adoption

### **Kolmogorov-Arnold Networks (KAN)**
- **Definition**: Learnable activation functions on edges
- **Innovation**: Interpretability, efficiency
- **Status**: Very new (2024)
- **Potential**: Scientific computing, symbolic regression

### **State Space Models (SSMs)**
- **Definition**: Continuous-time sequence models
- **Models**: S4, Mamba, Hyena
- **Advantage**: Linear-time inference vs. quadratic transformers
- **Use Case**: Very long sequences

### **Neural ODEs**
- **Definition**: Modeling hidden states as ODEs
- **Use Case**: Irregular time series, continuous depth
- **Training**: Adjoint method (backprop through ODE solver)
- **Applications**: Physics-informed ML

### **Capsule Networks**
- **Definition**: Groups of neurons encoding entity properties
- **Innovation**: Equivariance, part-whole relationships
- **Status**: Promising but limited adoption
- **Challenge**: Computational cost

### **Transformers with Linear Attention**
- **Definition**: Attention mechanisms with linear complexity
- **Models**: Linformer, Performer, FLASH Attention
- **Goal**: Scale to longer sequences
- **Tradeoff**: Approximation quality vs. speed

---

## SECTION 13: **DARPA & DEFENSE AI** (NEW)

### **DARPA AI Programs**
- **AI Next Campaign**: $2B investment in next-gen AI
- **Key Areas**: Explainability, robustness, common sense
- **Programs**: XAI, SAIL-ON, CHESS, KAIROS
- **Goal**: Trustworthy AI for defense

### **Explainable AI (XAI) Program**
- **Goal**: AI that can explain its decisions
- **Use Case**: Mission-critical defense applications
- **Requirements**: Transparent reasoning
- **Status**: Ongoing research

### **Assured Autonomy**
- **Definition**: Provably safe autonomous systems
- **Use Case**: Military autonomous vehicles/drones
- **Methods**: Formal verification, testing
- **Challenge**: Real-world complexity

### **AI for Command & Control**
- **Use Case**: Decision support for commanders
- **Features**: Real-time analysis, threat assessment
- **Requirements**: Speed, accuracy, explainability
- **Systems**: Classified/research

---

## SECTION 14: **AUTONOMOUS DRONE TECHNOLOGIES** (NEW)

### **Drone Navigation**
- **Methods**: GPS, visual odometry, SLAM
- **Sensors**: Camera, LiDAR, IMU
- **Algorithms**: Path planning, obstacle avoidance
- **Challenges**: GPS-denied environments

### **Drone Swarms**
- **Definition**: Coordinated multi-drone systems
- **Use Case**: Search & rescue, agriculture, military
- **Coordination**: Distributed algorithms, communication
- **Challenge**: Scalability, fault tolerance

### **Autonomous Target Recognition (ATR)**
- **Definition**: Identifying targets without human input
- **Method**: Computer vision + classification
- **Use Case**: Military reconnaissance
- **Ethics**: Autonomous weapons debate

### **Drone AI Control Systems**
- **Components**: Perception, planning, control
- **Methods**: RL for control, vision for perception
- **Levels**: Manual → assisted → fully autonomous
- **Regulation**: FAA rules, military protocols

### **Counter-Drone AI**
- **Definition**: Detecting and neutralizing hostile drones
- **Methods**: RF detection, acoustic, visual
- **Response**: Jamming, net capture, directed energy
- **Use Case**: Security, military

---

## SECTION 15: **ML FRAMEWORKS & LANGUAGES** (NEW)

### **PyTorch vs TensorFlow**
- **PyTorch**: Dynamic graphs, Pythonic, research-friendly
- **TensorFlow**: Static graphs (eager mode now available), production
- **Use Cases**: Research (PyTorch) vs. Production (TF, but PyTorch growing)
- **Ecosystem**: Both have extensive libraries

### **JAX**
- **Features**: NumPy + autograd + XLA compilation
- **Strengths**: Performance, functional programming
- **Use Case**: Research, high-performance computing
- **Weakness**: Steeper learning curve

### **ONNX (Open Neural Network Exchange)**
- **Purpose**: Interoperability between frameworks
- **Use Case**: Train in one framework, deploy in another
- **Support**: Most major frameworks
- **Benefit**: Flexibility

### **Hugging Face Transformers**
- **Purpose**: Pre-trained model zoo
- **Coverage**: NLP, vision, audio
- **Ease**: Simple API, minimal code
- **Community**: Large, active

### **LangChain**
- **Purpose**: Building LLM applications
- **Features**: Chains, agents, memory, tools
- **Use Case**: RAG, chatbots, autonomous agents
- **Language**: Python, JavaScript

---

## PROPOSED STRUCTURE FOR `ai_architectures.md` (NEW FILE)

**PURPOSE**: Detailed implementations with full code examples

### Contents:
1. **O3 Deep Reasoning Model** (full implementation from current doc)
2. **Tree of Thought with Parent's Attention** (full implementation)
3. **Standard Tree of Thought** (full implementation)
4. **Chain of Thought with Parent's Attention** (full implementation)
5. **BERT Architecture** (full implementation)
6. **4D Dilated Convolution** (full implementation)
7. **3D SOM** (full implementation)
8. **Vision Transformer (ViT)** (new, detailed)
9. **Diffusion Models** (new, detailed)
10. **RL Agent Architectures** (new, detailed)
11. **Embodied AI Architectures** (new, detailed)

Each entry includes:
- Full ASCII diagram
- Complete PyTorch implementation (100+ lines)
- Training code
- Performance analysis
- Research paper references

---

## CHANGES TO EXISTING SECTIONS IN `nn_vocabulary.md`

All existing sections will be REFORMATTED to the brief entry style:

### Example: **Attention Mechanisms** (Current Section)

**CURRENT**: Long explanations with code

**PROPOSED**:
```
## **ATTENTION MECHANISMS**

### **Self-Attention**
- **Definition**: Attention where query, key, value come from same sequence
- **Use Case**: Capturing dependencies within a sequence
- **Models**: BERT, GPT, all transformers
- **Code**: `attn = softmax(Q @ K.T / √d) @ V`

### **Cross-Attention**
- **Definition**: Attention between two different sequences
- **Use Case**: Encoder-decoder models, conditioning
- **Models**: T5, BART, image captioning models
- **Code**: `attn = softmax(Q_decoder @ K_encoder.T / √d) @ V_encoder`

### **Multi-Head Attention**
- **Definition**: Multiple attention heads in parallel
- **Use Case**: Attending to different representation subspaces
- **Models**: All transformers
- **Code**: `heads = [attn(Q_i, K_i, V_i) for i in range(h)]; concat(heads)`

[... continue for all attention types ...]
```

Same format applied to:
- Layer Types & Connectivity
- Convolutional Variants
- Recurrent Architectures
- Normalization Techniques
- Activation Functions
- Pooling & Downsampling
- Optimization Algorithms
- Loss Functions
- Regularization
- Graph Neural Networks
- etc.

---

## SUMMARY OF CHANGES

### What STAYS (reformatted to brief style):
- All existing sections
- All existing content (just made concise)
- Table of contents

### What MOVES (to ai_architectures.md):
- Example 1: O3 (detailed implementation)
- Example 2: ToT + Parent's Attention (detailed)
- Example 3: Standard ToT (detailed)
- Example 4: CoT + Parent's Attention (detailed)
- Example 5: BERT (detailed)
- Example 6: 4D Conv (detailed)
- Example 7: 3D SOM (detailed)

### What's NEW (in nn_vocabulary.md):
- Reasoning & Thinking Styles section
- Parent's Attention section
- Memory Types section
- AI Safety & Alignment section
- AI Terminology section
- AI Roles & Careers section
- AI Consciousness & Agency section
- Embodied & Robotic AI section
- Vision Systems section
- Audio & Speech Systems section
- Experimental Architectures section
- DARPA & Defense AI section
- Autonomous Drone Technologies section
- ML Frameworks & Languages section

### What's NEW (ai_architectures.md file):
- Entire file with detailed implementations

---

## IMPLEMENTATION PLAN

1. **Phase 1**: Create ai_architectures.md with moved examples
2. **Phase 2**: Add new sections to nn_vocabulary.md (brief format)
3. **Phase 3**: Reformat existing sections to brief format
4. **Phase 4**: Update table of contents
5. **Phase 5**: Add cross-references between documents

---

## APPROVAL REQUIRED

Please review this outline and approve:
- ✅ or ❌ Overall structure (2 files: main + architectures)
- ✅ or ❌ Brief entry format (definition, use case, models, 2-line code)
- ✅ or ❌ New sections list
- ✅ or ❌ Moving detailed examples to ai_architectures.md

Any changes or additions before implementation?
