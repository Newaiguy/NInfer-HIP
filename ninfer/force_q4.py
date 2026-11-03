# AMD port: v2 override to fit 16GB VRAM with only kernel-supported shapes.
# - attention/output + gdn/output -> q4 (5120x6144, supported by q4 linear_add)
# - mlp/down stays q5: q4 linear_add only admits 5120x6144 (hardcoded 5120 stride),
#   but q5 linear_add admits 5120x17408.
# - token_embedding / output_head q8 -> q6 (embedding + linear both support q6),
#   saves ~318MB each vs q8.
def configure(model, recipe, sources):
    for name, parameter in model.parameters.items():
        if name.startswith("text/token_embedding") or name.startswith("text/output_head"):
            recipe.assign(name, format="q6_g64_fp16", method="grouped_absmax")
            continue
        if not parameter.projection:
            continue
        if name.endswith(("/attention/output", "/gdn/output")):
            recipe.assign(name, format="q4_g64_fp16", method="grouped_absmax")
