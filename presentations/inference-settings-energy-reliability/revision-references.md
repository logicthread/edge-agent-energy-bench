# References for the added motivation and method material

These are primary-source background references, not measurements from the Mac
campaign. The numerical LFM results still come from the frozen campaign exports.

- [Chen et al., Do NOT Think That Much for 2+3=?](https://arxiv.org/html/2412.21187v2), sections 3.1–3.3: SimPO post-training and First-Correct Solutions plus Reflection. The paper's exact label is FCS+Reflection.
- [Meng et al., SimPO](https://arxiv.org/abs/2405.14734): preference optimization using a length-normalized reference-free reward. This does not itself establish agent energy savings.
- [Pope et al., Efficiently Scaling Transformer Inference](https://arxiv.org/abs/2211.05102): inference memory/latency tradeoffs. The slide's illustrative 10×–50× weight-byte ratio follows a conditional dense-model size comparison, not a reported experimental result from this paper or an assertion about undisclosed frontier models.
- [DeepSeekMath](https://arxiv.org/abs/2402.03300): GRPO background. Correctness-plus-token rewards in tool sandboxes are proposed here as a future adaptation.
- [LoRA](https://arxiv.org/abs/2106.09685) and [S-LoRA](https://arxiv.org/abs/2311.03285): compact task adaptations and adapter serving. Adapter sizes and switching overhead depend on recipe/runtime; S-LoRA's serving results do not establish Mac measurements.
- [XGrammar](https://github.com/mlc-ai/xgrammar) and [Outlines](https://github.com/dottxt-ai/outlines): structured-generation implementations. Syntax constraints do not guarantee complete generation or semantically correct function calls; tool-schema pruning remains a separate selection intervention.
- [FrugalGPT](https://arxiv.org/abs/2305.05176): model cascades as background for uncertainty-based escalation. It does not validate an entropy threshold, energy saving or privacy property for this edge campaign.
