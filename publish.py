from huggingface_hub import HfApi

api = HfApi()
user = api.whoami()["name"]
repo = f"{user}/lakeshore-ticket-sorter"
api.create_repo(repo, repo_type="model", exist_ok=True)
api.upload_folder(folder_path="model", repo_id=repo, repo_type="model")
print("Model:", f"https://huggingface.co/{repo}")
