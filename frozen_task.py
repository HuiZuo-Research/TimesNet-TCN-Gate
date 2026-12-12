"""Validate the declared physical task and data boundaries before any CLI run."""
def validate(config):
    expected={"context_length":160,"prediction_length":80,"samples_per_condition":1600,"conditions":[1,2,3,4],
              "sampling_interval_seconds":.0125,"columns":{"time":"t","pitch":"pitch","heave":"z"},
              "final_protocol":{"train":[0,1200],"validation_targets":[1200,1360],"test_targets":[1360,1600]}}
    for k,v in expected.items():
        if config.get(k)!=v:
            raise ValueError(f"Frozen task conflict in {k}: expected {v}, got {config.get(k)}")
    spans=[(f["name"],f["train"],f["validation_targets"]) for f in config["development_folds"]]
    if spans!=[("fold1",[0,720],[720,880]),("fold2",[0,960],[960,1120]),("fold3",[0,1200],[1200,1360])]:
        raise ValueError("E1 folds differ from the submitted protocol")
    budget=config["target_budget_protocol"]
    for k,v in {"source_train":[0,1200],"source_validation_targets":[1200,1360],"test_targets":[1360,1600],
                "source_conditions":[1,2,3],"target_condition":4,"budgets":[0,320,640,960,1200]}.items():
        if budget.get(k)!=v:
            raise ValueError(f"Frozen budget protocol conflict: {k}")
    r=config["revision"]
    if r["units"]!=["degree","mm"] or r["seeds"]!=list(range(42,52)):
        raise ValueError("Unexpected physical units or formal seed list")
    if config["training"]["eval_batch_size"]!=1:
        raise ValueError("Batch-level FFT requires the original inference batch size of one")

