"""Station labels used in the paper: AQS site 0032 = Station 1, 0059 = Station 2, 1069 = Station 3.
patch() makes every text matplotlib draws pass through relabel(), so plotting code that prints AQS IDs produces
figures with the paper's labels."""
import re

import matplotlib.text

NUM = {"0032": "1", "0059": "2", "1069": "3"}
ID = r"(?<![\d.,])(0032|0059|1069)(?![\d.,])"


def relabel(s):
    if not isinstance(s, str) or not re.search(ID, s):
        return s
    s = re.sub(r"\(0032, 1069\)", "(Stations 1 and 3)", s)
    s = re.sub(rf"(?:Station|Stn)\s+{ID}", lambda m: f"Station {NUM[m.group(1)]}", s)
    s = re.sub(rf"{ID}\s*[–-]\s*{ID}", lambda m: f"S{NUM[m.group(1)]}–S{NUM[m.group(2)]}", s)
    s = re.sub(rf"{ID} vs {ID}", lambda m: f"Station {NUM[m.group(1)]} vs Station {NUM[m.group(2)]}", s)
    return re.sub(ID, lambda m: f"Station {NUM[m.group(1)]}", s)



def patch():
    if getattr(matplotlib.text.Text, "_relabelled", False):
        return
    set_text = matplotlib.text.Text.set_text
    matplotlib.text.Text.set_text = lambda self, s: set_text(self, relabel(s) if isinstance(s, str) else s)
    matplotlib.text.Text._relabelled = True
