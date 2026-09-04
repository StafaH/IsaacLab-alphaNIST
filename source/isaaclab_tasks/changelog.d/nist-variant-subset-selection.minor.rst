Added
^^^^^

* Added subset selection for ``IsaacContrib-Factory-Variant-Franka`` / ``IsaacContrib-Factory-Variant-Video-Franka``.
  :class:`~isaaclab_tasks.contrib.nist.mdp.AssemblyVariantContext` now accepts any non-empty subset of
  :data:`~isaaclab_tasks.contrib.nist.assembly_variants.ASSEMBLY_VARIANT_NAMES` (in any order) for its
  ``variant_names`` parameter, instead of requiring the full 20-assembly catalog. Train or evaluate on
  a chosen set of assemblies via a Hydra override, e.g.::

      uv run isaaclab train --task IsaacContrib-Factory-Variant-Franka \
          "env.events.assembly_variants.params.variant_names=['rod_insert_12mm','nut_thread_m12']"

  The scene's mesh-variant bank still spans the full catalog (no change to scene load), so this only
  restricts which assemblies are ever sampled during reset.
