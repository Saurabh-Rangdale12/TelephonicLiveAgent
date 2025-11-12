# Use an official Python runtime as a parent image
 FROM python:3.11-slim

# Set the working directory in the container
WORKDIR /app

# Copy the requirements file into the container at /app
COPY requirements.txt .

# Install any needed packages specified in requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application's code into the container
COPY . .

# Make port 8080 available to the world outside this container
# Cloud Run expects the container to listen on the port defined by the PORT env var.
# The default is 8080.
EXPOSE 8080

# Define environment variables
# The PORT variable is automatically set by Cloud Run.
ENV PORT 8080

# Run main.py when the container launches
# Use gunicorn for a production-ready server
CMD exec gunicorn --workers 1 --threads 8 --timeout 0 -k uvicorn.workers.UvicornWorker main:app