"""Strategic classification with a linear cost (Hardt et al., 2016).

Labels are +1 (legit) and -1 (spam), and the score is z = <alpha, x>.
After gaming, a bar s with gaming level t accepts z > s - t, so the code
uses the cutoff k = s - t instead of the bar.
"""
