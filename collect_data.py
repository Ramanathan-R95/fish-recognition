# from inference_sdk import InferenceHTTPClient

from inference_sdk import InferenceHTTPClient

client = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key="jFVgcH2tm8iceE0PEKwn"
)

result = client.run_workflow(
    workspace_name="my-proj-csijm",
    workflow_id="detect-count-and-visualize-2",
    images={
        "image": "/home/beesto/fish/croaker/IMG_20251005_190314.jpg"
    },
    use_cache=True # cache workflow definition for 15 minutes
)

result = result[0]
print(result["count_objects"])
for i in result["predictions"]["predictions"] :
    print(i["class"],f"{int(i['confidence']*100)}%" )