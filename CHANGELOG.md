# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- The chart is an SVG file, and `matplotlib` is no longer a dependency. It brought Pillow, whose latest version has an
  advisory without a fix (CVE-2026-137940).

### Added

- Added four chunking strategies (fixed, recursive, semantic, structural), a deterministic seeded hashing embedder, a bundled CC0 QA snapshot, a reproducible recall@1/recall@5 and indexing-cost benchmark, Markdown table output and chart rendering.
- Initial project structure from the factory utility template.
