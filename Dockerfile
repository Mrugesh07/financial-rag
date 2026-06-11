# start from an official Python image
# slim version is smaller — doesn't include unnecessary system tools
FROM python:3.11-slim

# set the working directory inside the container
# all commands after this run from /app
WORKDIR /app

# copy requirements first — Docker caches this layer
# so if requirements don't change, it won't reinstall packages on every build
COPY requirements.txt .

# install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# copy the rest of the project into the container
COPY . .

# create folders the app expects to exist
RUN mkdir -p data index

# tell Docker this container listens on port 8501 (Streamlit)
EXPOSE 8501

# run the Streamlit app when the container starts
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
