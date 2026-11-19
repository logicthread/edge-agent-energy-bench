// Four-page native Typst recreation of approved Evaluation 1 slides 1, 3, 5 and 6.
// All measurements refer to the historical 150-task acquisition, not Edge BFCL 300.
#let ink = rgb("193249")
#let teal = rgb("00877a")
#let mint = rgb("67d7bc")
#let muted = rgb("5c6c7a")
#let paper = rgb("f5f7f9")
#let pale = rgb("e4f2ee")
#let rule = rgb("dfe6eb")
#let blue = rgb("4778b3")
#let purple = rgb("8b619f")
#let orange = rgb("c96935")
#let data = json("assets/baseline.json")

#set document(
  title: "Energy per Successful Agentic Task — Typst Preview",
  author: "Edge Agent Energy Bench project team",
  description: "Four representative pages recreated from the approved Evaluation 1 deck.",
)
#set text(font: "DejaVu Sans", size: 18pt, fill: ink)
#set par(leading: 0.55em, spacing: 0pt, justify: false)
#set page(width: 16in, height: 9in, margin: (x: 0.65in, y: 0.45in), footer-descent: 0pt)

#let footer(number, source, dark: false) = [
  #line(length: 100%, stroke: 0.6pt + if dark { rgb("425b62") } else { rule })
  #v(8pt)
  #grid(
    columns: (1fr, auto),
    gutter: 14pt,
    text(size: 9pt, fill: if dark { rgb("bed0d1") } else { muted }, source),
    text(size: 10pt, weight: "bold", fill: if dark { mint } else { teal }, number + " / 04"),
  )
]

#let header(section, title, subtitle: none, dark: false) = [
  #grid(
    columns: (0.3in, 1fr),
    gutter: 0.12in,
    [#v(5pt)#rect(width: 0.3in, height: 3pt, fill: if dark { mint } else { teal }, stroke: none)],
    text(size: 11pt, weight: "bold", fill: if dark { mint } else { teal }, upper(section)),
  )
  #v(0.28in)
  #text(size: 31pt, weight: "bold", fill: if dark { white } else { ink }, title)
  #if subtitle != none [
    #v(0.18in)
    #text(size: 16pt, fill: if dark { rgb("bed0d1") } else { muted }, subtitle)
  ]
]

#let metric(value, label, detail, color: teal) = block(
  width: 100%, height: 1.85in, fill: white,
  stroke: (left: 2pt + color), inset: (x: 15pt, y: 14pt),
)[
  #text(size: 12pt, weight: "bold", fill: muted, label)
  #v(11pt)
  #text(size: 38pt, weight: "bold", fill: color, value)
  #v(8pt)
  #text(size: 13pt, detail)
]

#let note(title, body, color: teal) = block(
  width: 100%, fill: pale, inset: 16pt, radius: 3pt,
)[
  #text(size: 18pt, weight: "bold", fill: color, title)
  #v(8pt)
  #text(size: 15pt, body)
]

// 01 — title and research question.
#page(fill: ink, footer: footer("01", "EDGE AGENT ENERGY BENCH  /  EVALUATION 1  /  TYPST PREVIEW", dark: true))[
  #header("Programming AI Accelerators · Evaluation 1", "Energy per successful agentic task", dark: true)
  #v(0.22in)
  #text(size: 17pt, fill: rgb("bed0d1"))[Small open-weight models on edge hardware · Apple M4 + RTX Blackwell]
  #v(0.68in)
  #grid(
    columns: (1fr, 3.5in), gutter: 0.65in,
    [
      #set text(fill: white)
      #text(size: 43pt, weight: "bold")[
        How much useful work\
        do we get per joule\
        and per gigabyte?
      ]
      #v(0.46in)
      #text(size: 20pt, fill: rgb("bed0d1"))[
        Task success, energy, latency and memory\
        measured together on real hardware.
      ]
      #v(0.58in)
      #text(size: 14pt, fill: mint)[Problem → measured baseline → approach → evidence]
    ],
    [
      #for (value, label) in (("150", "frozen tasks per setting"), ("9", "complete device/config settings"), ("2", "hardware-specific energy scopes")) [
        #text(size: 43pt, weight: "bold", fill: mint, value)
        #v(5pt)
        #text(size: 15pt, fill: white, label)
        #v(0.34in)
      ]
    ],
  )
]

// 02 — baseline and objective; same historical workload and hardware scopes.
#page(fill: paper, footer: footer("02", "SOURCE: APPROVED EVALUATION 1, PAGES 2–4 · HISTORICAL subset_150 · NO NEW MEASUREMENTS"))[
  #header(
    "Baseline & experimental setup",
    "A published-Q4 baseline, already measured.",
    subtitle: "The same frozen tasks and official strict checks for every complete setting.",
  )
  #v(0.36in)
  #grid(
    columns: (1fr, 1fr, 1fr, 1.5fr), gutter: 15pt,
    metric("100", "BFCL SINGLE-TURN", "Function selection and parameters"),
    metric("30", "BFCL MULTI-TURN", "Stateful tool-use trajectories", color: blue),
    metric("20", "τ² TELECOM SOLO", "Local simulator; no live network", color: purple),
    block(width: 100%, height: 1.85in, fill: ink, inset: 16pt)[
      #text(size: 12pt, weight: "bold", fill: mint)[PRIMARY OBJECTIVE]
      #v(12pt)
      #text(size: 29pt, weight: "bold", fill: white)[J / success]
      #v(8pt)
      #text(size: 16pt, fill: white)[Total task energy ÷ tasks passed]
      #v(8pt)
      #text(size: 12pt, fill: rgb("bed0d1"))[Failed-task energy stays in the total.]
    ],
  )
  #v(0.32in)
  #grid(
    columns: (1fr, 1fr), gutter: 18pt,
    note("M4 Air · 16 GB unified", [
      Four complete settings: MiniCPM thinking on/off, LFM QAD and Granite.\
      *Energy:* system task windows above idle, measured using PSTR.
    ]),
    note("RTX PRO 5000 · 48 GB VRAM", [
      Five complete settings: MiniCPM, LFM PTQ/QAD, Granite and Nemotron.\
      *Energy:* gross GPU-board sequence counter; CPU energy excluded.
    ]),
  )
  #v(0.32in)
  #text(size: 18pt, weight: "bold")[Controlled runtime settings]
  #v(9pt)
  #text(size: 16pt)[llama.cpp b11146 · batch 1 · greedy decoding · 16,384-token context · f16 KV]
  #v(9pt)
  #text(size: 14pt, fill: muted)[Thinking on where supported; thinking-off and LFM PTQ are ablations. Qwen has partial results and is excluded from the complete-setting frontier.]
]

// 03 — native editable table, generated from the approved architecture snapshot.
#page(fill: paper, footer: footer("03", "SOURCE: APPROVED EVALUATION 1, PAGE 5 · PINNED OFFICIAL CONFIGS · KV VALUES ARE COMPUTED"))[
  #header(
    "Model architectures · measured roster",
    "Five models, three architecture families.",
    subtitle: "Architecture determines context-state cost; weight size alone is not the operating footprint.",
  )
  #v(0.31in)
  #text(size: 14pt)[
    #set par(leading: 0.25em)
    #table(
      columns: (1.65fr, 3.8fr, 1.15fr, 1.15fr, 2.1fr),
      inset: (x: 12pt, y: 10pt),
      stroke: none,
      fill: (x, y) => if y == 0 { ink } else if calc.odd(y) { white } else { rgb("eaf0ed") },
      align: (left, left, left, right, left),
      table.header(
        ..("MODEL", "ARCHITECTURE / COMPOSITION", "Q / KV; d", "KV @ 16K", "RESULT COVERAGE").map(label => text(size: 11pt, weight: "bold", fill: white, label))
      ),
      ..data.architectures.map(row => (
        [#text(weight: "bold", row.model)],
        [#text(size: 12pt, fill: teal, row.family)#linebreak()#row.composition],
        [#row.heads#linebreak()#text(size: 12pt, fill: muted, row.dimension)],
        [#text(weight: "bold", fill: teal, row.kv)],
        [#text(size: 12pt, row.coverage)],
      )).flatten(),
    )
  ]
  #v(0.25in)
  #grid(
    columns: (1.05fr, 1fr), gutter: 18pt,
    note("Layer count is only part of the story", [
      MiniCPM: 42 attention layers, but only *2 KV heads*.\
      Granite: 40 attention layers and *8 KV heads*.\
      Their f16 attention KV is *0.66 vs 1.25 GiB* at 16K.
    ]),
    block(width: 100%, inset: 16pt)[
      #text(size: 15pt, weight: "bold")[Attention-KV memory]
      #v(8pt)
      #text(size: 16pt)[$2 times L_("attn") times H_("KV") times d times T times "bytes/value"$]
      #v(9pt)
      #text(size: 12pt, fill: muted)[
        Q/KV = query/key-value heads; d = head dimension.\
        Excludes weights, recurrent/convolution state and runtime buffers. Nemotron mixer stages are not full Transformer blocks.
      ]
    ],
  )
]

// 04 — original vector figures plus data-linked task distribution summaries.
#page(fill: paper, footer: footer("04", "SOURCE: APPROVED EVALUATION 1, PAGE 6 · VERTICAL BARS: 95% WILSON INTERVALS · P90 IS WORKLOAD SPREAD"))[
  #header(
    "Baseline results · energy / accuracy",
    "The same useful tradeoff appears on both devices.",
    subtitle: "LFM QAD has lower mean task energy than Granite within each device cohort; small accuracy gaps remain uncertain.",
  )
  #v(0.22in)
  #grid(
    columns: (1fr, 1fr), gutter: 24pt,
    ..data.devices.map(device => [
      #text(size: 18pt, weight: "bold", fill: teal, device.title)
      #v(6pt)
      #image(device.figure, width: 100%, height: 3.48in, fit: "contain")
      #v(8pt)
      #text(size: 10.5pt, weight: "bold", fill: muted)[TASK DISTRIBUTIONS · MEAN / MEDIAN / P90]
      #v(5pt)
      #text(size: 12pt)[
        #table(
          columns: (1.15fr, 1.65fr, 1.5fr),
          inset: (x: 7pt, y: 6pt), stroke: none,
          fill: (x, y) => if y == 0 { pale } else { white },
          table.header([*MODEL*], [*TASK ENERGY (J)*], [*LATENCY (s)*]),
          ..device.rows.map(row => (row.name, row.energy, row.latency)).flatten(),
        )
      ]
      #v(6pt)
      #text(size: 10pt, fill: muted, device.coverage)
    ]),
  )
  #v(0.18in)
  #block(width: 100%, fill: pale, inset: (x: 14pt, y: 10pt))[
    #text(size: 15pt, weight: "bold", fill: teal)[Compare configurations within each panel.]
    #h(6pt)
    #text(size: 13pt)[Energy scopes differ. RTX x-values use sequence means; task percentiles use valid task windows. One acquisition per setting.]
  ]
]
