#!/usr/bin/env python3
"""Read-only validator for the agensi-skill package.

Checks:
- Required package structure and files exist.
- SKILL.md exists, is non-empty, and has valid minimal YAML frontmatter.
- Markdown files are readable UTF-8 and non-empty.
- Internal relative Markdown links point to existing files.
- No obvious hardcoded API keys, tokens, or private keys appear in any file.

This script does NOT modify any files in the skill package or host repository.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

REQUIRED_FILES = [
    "SKILL.md",
    "README.md",
    "CHANGELOG.md",
    "LICENSE",
    "references/architecture.md",
    "references/setup-guide.md",
    "references/usage-guide.md",
    "references/troubleshooting.md",
    "scripts/validate_skill.py",
    "examples/example-1.md",
    "examples/example-2.md",
]

SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b")),
    ("OpenAI/generic sk- key", re.compile(r"\bsk-[A-Za-z0-9\-_]{20,}\b")),
    ("GitHub PAT", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("GitHub fine-grained PAT", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("AWS Access Key ID", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("LangSmith key", re.compile(r"\b(?:ls__|lsv2_)[A-Za-z0-9_\-]{20,}\b")),
    ("Slack token", re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}\b")),
    ("Private key block", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    (
        "Assigned GOOGLE_API_KEY/LANGCHAIN_API_KEY value",
        re.compile(
            r"\b(?:GOOGLE_API_KEY|LANGCHAIN_API_KEY)\s*=\s*(?!\s*$)(?!<YOUR_)(?!['\"]?<YOUR_)(?!['\"]?\s*$)[A-Za-z0-9_\-]{12,}"
        ),
    ),
]

LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")


def strip_fenced_code_blocks(text: str) -> str:
    """Remove triple-backtick fenced blocks before link scanning."""
    lines: list[str] = []
    in_fence = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
            lines.append("")
            continue
        lines.append("" if in_fence else line)
    return "\n".join(lines)


def validate_frontmatter(skill_md: Path, skill_dir: Path) -> list[str]:
    """Validate basic Agent Skills / Agensi YAML frontmatter without third-party deps."""
    errors: list[str] = []
    content = skill_md.read_text(encoding="utf-8")
    if not content.strip():
        return ["SKILL.md is empty."]

    if not content.startswith("---"):
        return ["SKILL.md must begin with YAML frontmatter ('---')."]

    parts = content.split("---", 2)
    if len(parts) < 3:
        return ["SKILL.md YAML frontmatter is missing closing '---'."]

    fm_text = parts[1]
    name_match = re.search(r"^name:\s*['\"]?([^'\"\r\n]+?)['\"]?\s*$", fm_text, re.MULTILINE)
    desc_match = re.search(r"^description:\s*['\"]?(.+?)['\"]?\s*$", fm_text, re.MULTILINE)

    if not name_match:
        errors.append("SKILL.md frontmatter missing required 'name' field.")
    else:
        name = name_match.group(1).strip()
        if not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?", name) or "--" in name:
            errors.append(
                f"SKILL.md frontmatter 'name' ({name!r}) must use lowercase letters, digits, and single hyphens only."
            )
        if len(name) > 64:
            errors.append(f"SKILL.md frontmatter 'name' exceeds 64 characters ({len(name)}).")
        if name != skill_dir.name:
            errors.append(
                f"SKILL.md frontmatter 'name' ({name!r}) does not match folder name ({skill_dir.name!r})."
            )

    if not desc_match:
        errors.append("SKILL.md frontmatter missing required 'description' field.")
    else:
        desc = desc_match.group(1).strip()
        if not desc:
            errors.append("SKILL.md frontmatter 'description' must not be empty.")
        if len(desc) > 1024:
            errors.append(f"SKILL.md frontmatter 'description' exceeds 1024 characters ({len(desc)}).")

    return errors


def check_links(md_path: Path, skill_dir: Path) -> list[str]:
    """Verify internal relative markdown links resolve to existing files inside skill_dir."""
    errors: list[str] = []
    raw = md_path.read_text(encoding="utf-8")
    cleaned = strip_fenced_code_blocks(raw)

    for lineno, line in enumerate(cleaned.splitlines(), start=1):
        for match in LINK_RE.finditer(line):
            target = match.group(1).strip()
            if not target or target.startswith(("#", "http://", "https://", "mailto:")):
                continue
            # Drop optional link title and URL fragment
            target_no_title = target.split()[0].strip("<>")
            rel_path_str = target_no_title.split("#", 1)[0]
            if not rel_path_str:
                continue
            resolved = (md_path.parent / rel_path_str).resolve()
            if not resolved.exists():
                errors.append(
                    f"Broken link in {md_path.relative_to(skill_dir)}:{lineno} -> {target_no_title!r}"
                )
    return errors


def scan_secrets(file_path: Path, skill_dir: Path) -> list[str]:
    """Scan a text file for obvious hardcoded secret patterns (never prints matched secret)."""
    errors: list[str] = []
    try:
        text = file_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return errors

    # Skip inspecting our own regex definitions inside validate_skill.py
    if file_path.resolve() == Path(__file__).resolve():
        return errors

    for lineno, line in enumerate(text.splitlines(), start=1):
        for label, pattern in SECRET_PATTERNS:
            if pattern.search(line):
                errors.append(
                    f"Potential secret ({label}) in {file_path.relative_to(skill_dir)}:{lineno}"
                )
    return errors


def main() -> int:
    skill_dir = Path(__file__).resolve().parent.parent
    print(f"Validating skill package: {skill_dir}")

    errors: list[str] = []
    warnings: list[str] = []

    # 1. Required files check
    for rel in REQUIRED_FILES:
        path = skill_dir / rel
        if not path.is_file():
            errors.append(f"Missing required file: {rel}")

    # 2. SKILL.md existence, non-empty, and frontmatter
    skill_md = skill_dir / "SKILL.md"
    if skill_md.is_file():
        errors.extend(validate_frontmatter(skill_md, skill_dir))

    # 3. Markdown readability & relative links
    md_files = sorted(skill_dir.rglob("*.md"))
    for md_path in md_files:
        try:
            content = md_path.read_text(encoding="utf-8")
            if not content.strip():
                errors.append(f"Markdown file is empty: {md_path.relative_to(skill_dir)}")
                continue
        except Exception as exc:
            errors.append(f"Unreadable markdown file {md_path.relative_to(skill_dir)}: {exc}")
            continue
        errors.extend(check_links(md_path, skill_dir))

    # 4. Secret scan across all files in package
    all_files = sorted(p for p in skill_dir.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    for fp in all_files:
        errors.extend(scan_secrets(fp, skill_dir))

    # 5. Soft warning for extensionless files (relevant for some marketplace preflight checks)
    for fp in all_files:
        if not fp.suffix:
            warnings.append(
                f"Extensionless file detected: {fp.relative_to(skill_dir)} "
                "(some marketplace validators prefer extensions such as LICENSE.txt)."
            )

    print(f"Checked {len(all_files)} file(s), {len(md_files)} markdown file(s).")
    if warnings:
        print("\nWARNINGS:")
        for w in warnings:
            print(f"  - {w}")

    if errors:
        print("\nVALIDATION FAILED:")
        for err in errors:
            print(f"  - {err}")
        return 1

    print("\nVALIDATION PASSED: All structural, markdown, link, and secret checks succeeded.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
