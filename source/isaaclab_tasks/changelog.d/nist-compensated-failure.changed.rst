* Capped finite-horizon NIST control costs at the failure budget and charged only the unspent
  remainder on failure, including timeout. With gamma=1, failed episodes now have equal total
  returns without positive terminal rewards. Added the remaining budget to the value critic's
  inputs; start new training runs because existing finite-success critic checkpoints lack this input.
