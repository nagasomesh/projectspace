import boto3
import config

def delete():
    print("================================================")
    print("Deleting SageMaker Endpoint")
    print("================================================")
    
    session = boto3.Session(region_name=config.AWS_REGION)
    sagemaker_client = session.client('sagemaker')
    
    endpoint_name = config.SAGEMAKER_ENDPOINT_NAME
    
    try:
        print(f"Deleting endpoint: {endpoint_name}...")
        sagemaker_client.delete_endpoint(EndpointName=endpoint_name)
        
        # Also try to delete the endpoint config and model to completely clean up
        try:
            sagemaker_client.delete_endpoint_config(EndpointConfigName=endpoint_name)
            sagemaker_client.delete_model(ModelName=endpoint_name)
        except Exception as e:
            pass # Ignore if config/model names differ from endpoint name
            
        print("\nSuccessfully sent delete request.")
        print("You will no longer be charged for this endpoint.")
    except Exception as e:
        print(f"\nError deleting endpoint: {e}")
        print("Please log in to the AWS Console -> Amazon SageMaker -> Inference -> Endpoints to manually delete it.")

if __name__ == "__main__":
    delete()
