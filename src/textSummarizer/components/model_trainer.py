
import os
import torch

from datasets import load_from_disk

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    set_seed
)

from peft import (
    LoraConfig,
    TaskType,
    get_peft_model
)

from textSummarizer.logging import logger
from textSummarizer.entity.config_entity import ModelTrainerConfig


class ModelTrainer:

    def __init__(self, config: ModelTrainerConfig):
        self.config = config

    def train(self):

        try:

            logger.info("Starting PEGASUS model training")

            # --------------------------------------------------
            # 1. Set random seed and device
            # --------------------------------------------------

            set_seed(42)

            device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )

            if device.type == "cuda":

                logger.info(
                    f"Using GPU: {torch.cuda.get_device_name(0)}"
                )

                torch.cuda.empty_cache()

            else:
                logger.info("Using CPU")

            # --------------------------------------------------
            # 2. Load tokenizer
            # --------------------------------------------------

            tokenizer = AutoTokenizer.from_pretrained(
                self.config.model_ckpt
            )

            logger.info("Tokenizer loaded successfully")

            # --------------------------------------------------
            # 3. Load PEGASUS model in FP32
            # --------------------------------------------------

            model, loading_info = AutoModelForSeq2SeqLM.from_pretrained(
                self.config.model_ckpt,
                torch_dtype=torch.float32,
                output_loading_info=True
            )

            missing_keys = loading_info.get("missing_keys", [])

            if missing_keys:

                logger.warning(
                    f"Missing checkpoint keys: {missing_keys}"
                )

            unexpected_keys = loading_info.get(
                "unexpected_keys", []
            )

            if unexpected_keys:

                logger.warning(
                    f"Unexpected checkpoint keys: {unexpected_keys}"
                )

            model.to(device)

            logger.info("PEGASUS model loaded successfully")

            # Disable cache for gradient checkpointing
            model.config.use_cache = False

            # --------------------------------------------------
            # 4. Enable gradient checkpointing
            # --------------------------------------------------

            if self.config.gradient_checkpointing:

                model.gradient_checkpointing_enable()

                model.enable_input_require_grads()

                logger.info(
                    "Gradient checkpointing enabled"
                )

            # --------------------------------------------------
            # 5. Configure LoRA
            # --------------------------------------------------

            lora_config = LoraConfig(

                task_type=TaskType.SEQ_2_SEQ_LM,

                inference_mode=False,

                r=self.config.lora_r,

                lora_alpha=self.config.lora_alpha,

                lora_dropout=self.config.lora_dropout,

                target_modules=["q_proj", "v_proj"],

                bias="none"
            )

            model = get_peft_model(
                model,
                lora_config
            )

            model.print_trainable_parameters()

            trainable_parameters = sum(
                parameter.numel()
                for parameter in model.parameters()
                if parameter.requires_grad
            )

            logger.info(
                f"Trainable parameters: {trainable_parameters}"
            )

            # --------------------------------------------------
            # 6. Load transformed SAMSum dataset
            # --------------------------------------------------

            dataset = load_from_disk(
                str(self.config.data_path)
            )

            if "train" not in dataset:

                raise ValueError(
                    "Training split not found"
                )

            if "validation" not in dataset:

                raise ValueError(
                    "Validation split not found"
                )

            train_dataset = dataset["train"]

            validation_dataset = dataset["validation"]

            required_columns = [
                "input_ids",
                "attention_mask",
                "labels"
            ]

            for column in required_columns:

                if column not in train_dataset.column_names:

                    raise ValueError(
                        f"Missing training column: {column}"
                    )

                if column not in validation_dataset.column_names:

                    raise ValueError(
                        f"Missing validation column: {column}"
                    )

            logger.info(
                "SAMSum dataset loaded and validated"
            )

            # --------------------------------------------------
            # 7. Select training dataset
            # --------------------------------------------------

            if self.config.smoke_test:

                # Small dataset for pipeline testing

                train_size = min(
                    64,
                    len(train_dataset)
                )

                validation_size = min(
                    16,
                    len(validation_dataset)
                )

                train_dataset = train_dataset.select(
                    range(train_size)
                )

                validation_dataset = validation_dataset.select(
                    range(validation_size)
                )

                logger.info(
                    "Smoke test dataset selected"
                )

            else:

                # Select configurable training subset

                train_size = min(
                    self.config.train_subset_size,
                    len(train_dataset)
                )

                train_dataset = (
                    train_dataset
                    .shuffle(seed=42)
                    .select(range(train_size))
                )

                # Keep the complete validation dataset

                logger.info(
                    f"Training subset selected: {train_size} samples"
                )

            logger.info(
                f"Training samples: {len(train_dataset)}"
            )

            logger.info(
                f"Validation samples: {len(validation_dataset)}"
            )

            # --------------------------------------------------
            # 8. Create data collator
            # --------------------------------------------------

            data_collator = DataCollatorForSeq2Seq(
                tokenizer=tokenizer,
                model=model
            )

            # --------------------------------------------------
            # 9. Validate dataset token IDs
            # --------------------------------------------------

            vocab_size = model.config.vocab_size

            def validate_example(example, split_name):

                for key in ["input_ids", "labels"]:

                    values = example[key]

                    if not values:

                        raise ValueError(
                            f"Empty {key} in {split_name} dataset"
                        )

                    if key == "labels":

                        invalid_values = [
                            token_id
                            for token_id in values
                            if token_id != -100
                            and (
                                token_id < 0
                                or token_id >= vocab_size
                            )
                        ]

                    else:

                        invalid_values = [
                            token_id
                            for token_id in values
                            if token_id < 0
                            or token_id >= vocab_size
                        ]

                    if invalid_values:

                        raise ValueError(
                            f"Invalid token IDs in {split_name}: "
                            f"{invalid_values[:10]}"
                        )

            validate_example(
                train_dataset[0],
                "training"
            )

            validate_example(
                validation_dataset[0],
                "validation"
            )

            logger.info(
                "Dataset token IDs validated successfully"
            )

            # --------------------------------------------------
            # 10. Check initial validation batch
            # --------------------------------------------------

            validation_batch = data_collator(
                [validation_dataset[0]]
            )

            validation_batch = {
                key: value.to(device)
                for key, value in validation_batch.items()
                if isinstance(value, torch.Tensor)
            }

            logger.info(
                "Validation batch details:"
            )

            for key, value in validation_batch.items():

                logger.info(
                    f"{key}: shape={value.shape}, "
                    f"dtype={value.dtype}"
                )

                if not torch.isfinite(value).all():

                    raise ValueError(
                        f"Non-finite values found in {key}"
                    )

            labels = validation_batch["labels"]

            valid_labels = labels[labels != -100]

            if valid_labels.numel() == 0:

                raise ValueError(
                    "All validation labels are -100"
                )

            logger.info(
                f"Valid validation labels: "
                f"{valid_labels.numel()}"
            )

            # --------------------------------------------------
            # 11. Check model parameters
            # --------------------------------------------------

            for name, parameter in model.named_parameters():

                if not torch.isfinite(parameter).all():

                    raise ValueError(
                        f"Non-finite model parameter: {name}"
                    )

            logger.info(
                "All model parameters are finite"
            )

            # --------------------------------------------------
            # 12. Initial forward pass in FP32
            # --------------------------------------------------

            model.eval()

            with torch.no_grad():

                validation_output = model(
                    **validation_batch
                )

                initial_validation_loss = (
                    validation_output.loss
                )

                validation_logits = (
                    validation_output.logits
                )

            logger.info(
                f"Initial validation loss: "
                f"{initial_validation_loss.item()}"
            )

            logger.info(
                f"Logits contain NaN: "
                f"{torch.isnan(validation_logits).any().item()}"
            )

            logger.info(
                f"Logits contain Inf: "
                f"{torch.isinf(validation_logits).any().item()}"
            )

            if not torch.isfinite(initial_validation_loss):

                raise ValueError(
                    "Initial validation loss is NaN or Inf. "
                    "Training stopped."
                )

            if not torch.isfinite(validation_logits).all():

                raise ValueError(
                    "Model generated non-finite logits. "
                    "Training stopped."
                )

            logger.info(
                "Initial validation check passed"
            )

            model.train()

            # --------------------------------------------------
            # 13. Configure training arguments
            # --------------------------------------------------

            use_fp16 = (
                self.config.fp16
                and device.type == "cuda"
            )

            training_args = Seq2SeqTrainingArguments(

                output_dir=str(self.config.root_dir),

                num_train_epochs=(
                    self.config.num_train_epochs
                ),

                learning_rate=(
                    self.config.learning_rate
                ),

                weight_decay=(
                    self.config.weight_decay
                ),

                per_device_train_batch_size=(
                    self.config.per_device_train_batch_size
                ),

                per_device_eval_batch_size=(
                    self.config.per_device_eval_batch_size
                ),

                gradient_accumulation_steps=(
                    self.config.gradient_accumulation_steps
                ),

                warmup_steps=(
                    self.config.warmup_steps
                ),

                max_grad_norm=(
                    self.config.max_grad_norm
                ),

                fp16=use_fp16,

                gradient_checkpointing=(
                    self.config.gradient_checkpointing
                ),

                evaluation_strategy=(
                    self.config.evaluation_strategy
                ),

                save_strategy=(
                    self.config.save_strategy
                ),

                save_total_limit=(
                    self.config.save_total_limit
                ),

                logging_strategy="steps",

                logging_steps=(
                    self.config.logging_steps
                ),

                report_to="none",

                predict_with_generate=False,

                remove_unused_columns=False,

                dataloader_num_workers=0,

                eval_accumulation_steps=1,

                optim="adamw_torch",

                seed=42
            )

            # --------------------------------------------------
            # 14. Initialize Seq2SeqTrainer
            # --------------------------------------------------

            trainer = Seq2SeqTrainer(

                model=model,

                args=training_args,

                train_dataset=train_dataset,

                eval_dataset=validation_dataset,

                data_collator=data_collator,

                processing_class=tokenizer
            )

            # Explicit labels for PEFT / LoRA
            trainer.label_names = ["labels"]

            logger.info(
                "Trainer initialized successfully"
            )

            # --------------------------------------------------
            # 15. Start training
            # --------------------------------------------------

            logger.info(
                "Starting PEGASUS LoRA training"
            )

            train_result = trainer.train()

            logger.info(
                f"Training metrics: {train_result.metrics}"
            )

            # --------------------------------------------------
            # 16. Evaluate trained model
            # --------------------------------------------------

            logger.info(
                "Starting final validation"
            )

            eval_results = trainer.evaluate()

            logger.info(
                f"Evaluation metrics: {eval_results}"
            )

            eval_loss = eval_results.get(
                "eval_loss"
            )

            if (
                eval_loss is None
                or not torch.isfinite(
                    torch.tensor(eval_loss)
                ).item()
            ):

                raise ValueError(
                    f"Invalid evaluation loss: {eval_loss}. "
                    "Final model will not be saved."
                )

            logger.info(
                f"Final validation loss: {eval_loss:.6f}"
            )

            # --------------------------------------------------
            # 17. Save LoRA model and tokenizer
            # --------------------------------------------------

            final_model_path = os.path.join(
                str(self.config.root_dir),
                "final_model"
            )

            tokenizer_path = os.path.join(
                str(self.config.root_dir),
                "tokenizer"
            )

            os.makedirs(
                final_model_path,
                exist_ok=True
            )

            os.makedirs(
                tokenizer_path,
                exist_ok=True
            )

            trainer.model.save_pretrained(
                final_model_path
            )

            tokenizer.save_pretrained(
                tokenizer_path
            )

            logger.info(
                f"LoRA model saved at: {final_model_path}"
            )

            logger.info(
                f"Tokenizer saved at: {tokenizer_path}"
            )

            logger.info(
                "PEGASUS model training completed successfully"
            )

        except Exception as e:

            logger.exception(
                f"Error occurred during model training: {str(e)}"
            )

            raise
