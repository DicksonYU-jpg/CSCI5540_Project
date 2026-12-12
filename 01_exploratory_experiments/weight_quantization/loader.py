import os
from huggingface_hub import HfApi, snapshot_download

def download_model(model_name_or_path: str, local_dir: str = "./downloaded_model") -> str:
    """
    Downloads any model (original base model or your custom quantized checkpoint) 
    from the Hugging Face Hub to a local directory.
    
    Args:
        model_name_or_path (str): The HF repo ID (e.g., 'Qwen/Qwen3.5-0.8B' or 'your-username/Qwen3.5-0.8B-AWQ').
        local_dir (str): Local destination folder.
        
    Returns:
        str: Absolute or relative local path where the model is stored.
    """
    hf_token = os.environ.get("HF_TOKEN")
    print(f"-> Downloading model '{model_name_or_path}' into '{local_dir}'...")
    
    os.makedirs(local_dir, exist_ok=True)
    
    downloaded_path = snapshot_download(
        repo_id=model_name_or_path,
        local_dir=local_dir,
        token=hf_token,
        resume_download=True
    )
    print(f"-> Successfully downloaded to: {downloaded_path}")
    return downloaded_path


def upload_model(local_dir: str, target_repo_id: str, commit_message: str = "Upload model/quantized checkpoint") -> None:
    """
    Uploads a local directory containing model weights to your Hugging Face repository.
    
    Args:
        local_dir (str): Local folder containing safetensors, config, tokenizer, etc.
        target_repo_id (str): Target HF repository ID (e.g., 'your-username/Qwen3.5-0.8B-AWQ-4bit').
        commit_message (str): Git commit message for the upload.
    """
    hf_token = os.environ.get("HF_TOKEN")
    api = HfApi(token=hf_token)
    
    print(f"-> Ensuring target repository '{target_repo_id}' exists on Hugging Face...")
    api.create_repo(repo_id=target_repo_id, repo_type="model", exist_ok=True)
    
    print(f"-> Uploading contents of '{local_dir}' to '{target_repo_id}'...")
    api.upload_folder(
        folder_path=local_dir,
        repo_id=target_repo_id,
        repo_type="model",
        commit_message=commit_message,
        token=hf_token
    )
    print(f"-> Successfully uploaded! Model live at: https://huggingface.co/{target_repo_id}")


if __name__ == "__main__":
    # Example execution test:
    # 1. Download base model
    download_model("Qwen/Qwen3.5-0.8B", "./qwen_base")
    
    # 2. Upload your custom checkpoint later
    # upload_model("./qwen_base", "your-username/Qwen3.5-0.8B-Test")
    pass
