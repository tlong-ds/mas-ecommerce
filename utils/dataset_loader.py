import os
import logging
from datasets import load_dataset, load_from_disk

logger = logging.getLogger("SupervisorAgent.DatasetLoader")

def load_and_cache_dataset(repo_id: str, split: str, config_name: str = None, cache_dir: str = "data"):
    """
    Checks if a dataset split is already cached locally in the repository.
    If yes, loads from disk. If not, downloads from HF Hub and saves it to disk.
    """
    # Create a unique local folder name
    folder_name = repo_id.replace("/", "_")
    if config_name:
        folder_name += f"_{config_name}"
    folder_name += f"_{split}"
    
    # Save datasets directly inside the repository under a 'data' folder
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    target_path = os.path.join(project_root, cache_dir, folder_name)
    
    if os.path.exists(target_path):
        logger.info(f"Loading dataset '{repo_id}' ({split}) from local cache: '{target_path}'")
        print(f"Loading '{repo_id}' ({split}) from local cache...")
        return load_from_disk(target_path)
        
    logger.info(f"Dataset '{repo_id}' ({split}) not found in cache. Downloading from HF Hub...")
    print(f"Downloading '{repo_id}' ({split}) from Hugging Face Hub...")
    
    hf_cache_path = os.path.join(project_root, cache_dir, ".hf_cache")
    if config_name:
        ds = load_dataset(repo_id, config_name, split=split, cache_dir=hf_cache_path)
    else:
        ds = load_dataset(repo_id, split=split, cache_dir=hf_cache_path)
        
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    logger.info(f"Caching dataset split to '{target_path}'")
    print(f"Caching dataset to '{target_path}' for future runs...")
    ds.save_to_disk(target_path)
    
    return ds
