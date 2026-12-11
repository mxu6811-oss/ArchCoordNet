"""Model and preprocessing constants used in the reported experiments."""

# The misspelled name is retained as an alias for historical checkpoint scripts.
fixed_point_order = ["Mesial", "Distal", "InnerPoint", "OuterPoint", "FacialPoint"]
matched_point_order = ["Cusp"]
fxiedPorder = fixed_point_order
matchPorder = matched_point_order

fxid_tnums = 5
match_tnums = 5
maxlandnums = 10  # five fixed targets plus at most five cusp targets
tooth_nums = 16
sam_points = 512
Angles = list(range(0, 31))
max_remove_nums = 4

# Kept for backward compatibility with the original loaders.
tooth_landmark_nums = [5] * tooth_nums
