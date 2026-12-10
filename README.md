# TensorGarden

A personal digital garden for AI and machine learning notes, built with [Quartz v4](https://quartz.jzhao.xyz/).

## Quick Start

```bash
# Install dependencies
npm install

# Start local preview server with hot reload (http://localhost:8080)
npx quartz build --serve

# Build static site for production
npx quartz build
```

## Project Structure

```text
TensorGarden/
├── content/             # Markdown notes & domain-local SVG assets
│   ├── index.md
│   ├── 概率论与数理统计/
│   ├── 机器学习/
│   └── NLP/
├── diagrams/            # Code-generated open-canvas SVG diagram sources
│   ├── README.md        # Diagram convention
│   ├── lg_svg.py        # Shared SVG primitives
│   └── nlp/
├── quartz/              # Quartz framework & styles
├── quartz.config.ts     # Site configuration
└── quartz.layout.ts     # Page layout configuration
```
