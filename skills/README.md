# Skills

An Agent Skill is a directory with a `SKILL.md` file. Put each one here:

```text
skills/
  code-review/
    SKILL.md
  release-notes/
    SKILL.md
```

`docker-compose.yml` mounts this directory read-only at `/app/skills`, which is
the default `SKILLS_DIR`. Discovery reads `SKILL.md` files only, so this file is
never mistaken for a skill.

The format is described in [docs/extensions.md](../docs/extensions.md). No skill
script is run automatically: a skill carries instructions, nothing more.
