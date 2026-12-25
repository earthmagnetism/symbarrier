#!/bin/sh
# Rebuild index.html from web_intro.md, user_guide.md and web_end.md (needs pandoc 3).
cd "$(dirname "$0")" && python3 - <<'P'
import os, subprocess
guide = open("user_guide.md").read()
text = "\n\n".join([open("web_intro.md").read(), guide[guide.index("## 1. Concepts"):], open("web_end.md").read()])
template = open("template.html").read().replace("$styles.css()$", open("style.css").read())
open("_template.html", "w").write(template)
subprocess.run(["pandoc", "-f", "markdown", "-t", "html5", "-s", "--toc", "--toc-depth=2", "--no-highlight",
                "--shift-heading-level-by=-1", "-M", "title=symbarrier",
                "-M", "subtitle=Symmetry quotient networks for energy barriers in magnetic grains",
                "--template=_template.html", "-o", "index.html"], input=text, text=True, check=True)
os.remove("_template.html")
P
