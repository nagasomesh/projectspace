import os
import time
import json
import boto3
from sagemaker.jumpstart.model import JumpStartModel
import sagemaker
import config

def get_or_create_sagemaker_role():
    iam_client = boto3.client('iam', region_name=config.AWS_REGION)
    role_name = "SageMakerExecutionRole-ImageSearch"
    
    try:
        response = iam_client.get_role(RoleName=role_name)
        return response['Role']['Arn']
    except iam_client.exceptions.NoSuchEntityException:
        print(f"Creating new IAM Role '{role_name}' for SageMaker...")
        
        assume_role_policy = {
            "Version": "2012-10-17",
            "Statement": [
                {
                    "Effect": "Allow",
                    "Principal": {"Service": "sagemaker.amazonaws.com"},
                    "Action": "sts:AssumeRole"
                }
            ]
        }
        
        response = iam_client.create_role(
            RoleName=role_name,
            AssumeRolePolicyDocument=json.dumps(assume_role_policy),
            Description="Role used by the Voice Image Search project for SageMaker JumpStart."
        )
        role_arn = response['Role']['Arn']
        
        iam_client.attach_role_policy(
            RoleName=role_name,
            PolicyArn='arn:aws:iam::aws:policy/AmazonSageMakerFullAccess'
        )
        
        print("Waiting 10 seconds for IAM Role permissions to propagate...")
        time.sleep(10)
        return role_arn

def deploy():
    print("================================================")
    print("Deploying SageMaker Endpoint")
    print("This will take about 5-10 minutes to complete.")
    print("Note: AWS charges an hourly rate while this endpoint is running!")
    print("================================================\n")
    
    boto_session = boto3.Session(region_name=config.AWS_REGION)
    sagemaker_session = sagemaker.Session(boto_session=boto_session)
    
    # Get or create the required SageMaker Execution Role
    role_arn = get_or_create_sagemaker_role()
    print(f"Using IAM Role: {role_arn}\n")
    
    model_id = "huggingface-textembedding-all-MiniLM-L6-v2"
    
    print(f"Fetching JumpStart model: {model_id}...")
    my_model = JumpStartModel(
        model_id=model_id, 
        sagemaker_session=sagemaker_session,
        role=role_arn
    )
    
    print("Deploying model to an endpoint... (Please wait)")
    predictor = my_model.deploy()
    
    endpoint_name = predictor.endpoint_name
    print("\n================================================")
    print("Deployment Successful!")
    print(f"Your Endpoint Name is: {endpoint_name}")
    print("================================================")
    print("\nACTION REQUIRED:")
    print("1. Open 'config.py'")
    print(f"2. Change SAGEMAKER_ENDPOINT_NAME to '{endpoint_name}'")
    print("3. If you want the .exe to work, re-run: python build.py")
    print("4. When you are completely done testing the project, make sure to delete the endpoint to avoid hourly charges!")

if __name__ == "__main__":
    deploy()

