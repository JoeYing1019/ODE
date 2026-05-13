import hydra

from vision_deepresearch_async_workflow.deepresearch_tools_async_executor import (
    get_all_tools,
)
from vision_deepresearch_async_workflow.deepresearch_workflow import (
    DeepResearchWorkflow,
)

from rllm.data.dataset import DatasetRegistry
from rllm.rewards.reward_fn import deepresearch_reward_fn_async
from rllm.trainer.agent_trainer import AgentTrainer


@hydra.main(
    config_path="pkg://rllm.trainer.config",
    config_name="agent_ppo_trainer_megatron",
    version_base=None,
)
def main(config):
    dataset_name = getattr(config.data, "dataset_name", "Vision-DeepResearch-QA")
    train_dataset = DatasetRegistry.load_dataset(dataset_name, "train")
    test_dataset = DatasetRegistry.load_dataset(dataset_name, "test")

    if train_dataset is None:
        raise ValueError(
            f"DatasetRegistry dataset '{dataset_name}' with split 'train' was not found."
        )
    if test_dataset is None:
        raise ValueError(
            f"DatasetRegistry dataset '{dataset_name}' with split 'test' was not found."
        )

    trainer = AgentTrainer(
        workflow_class=DeepResearchWorkflow,
        workflow_args={
            "reward_function": deepresearch_reward_fn_async,
            "tools": get_all_tools(),
        },
        config=config,
        train_dataset=train_dataset,
        val_dataset=test_dataset,
    )
    trainer.train()


if __name__ == "__main__":
    main()
