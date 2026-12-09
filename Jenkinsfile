pipeline {
  agent none

  options {
    timestamps()
    timeout(time: 30, unit: 'MINUTES')
    disableConcurrentBuilds()
    buildDiscarder(logRotator(numToKeepStr: '20'))
  }

  environment {
    UV_LINK_MODE = 'copy'
  }

  stages {
    stage('Quality gate') {
      agent {
        docker {
          image 'ghcr.io/astral-sh/uv:python3.12-bookworm-slim'
        }
      }
      stages {
        stage('Deps') {
          steps {
            sh 'uv sync --frozen --group dev'
          }
        }
        stage('Quality') {
          parallel {
            stage('Lint') {
              steps {
                sh 'uv run ruff check heimdall tests'
              }
            }
            stage('Format') {
              steps {
                sh 'uv run ruff format --check heimdall tests'
              }
            }
            stage('Types') {
              steps {
                sh 'uv run mypy heimdall'
              }
            }
          }
        }
        stage('Test') {
          steps {
            sh 'uv run pytest -q'
          }
          post {
            always {
              junit allowEmptyResults: true, testResults: 'junit.xml'
              archiveArtifacts artifacts: 'coverage.xml,junit.xml',
                               allowEmptyArchive: true,
                               fingerprint: true
            }
          }
        }
      }
      post {
        always {
          cleanWs()
        }
      }
    }

    stage('Docker') {
      when {
        beforeAgent true
        buildingTag()
        tag pattern: 'v*', comparator: 'GLOB'
      }
      agent any
      stages {
        stage('Build images') {
          steps {
            sh '''
              docker build --target slim -t heimdall:slim .
              docker build --target embeddings -t heimdall:embeddings .
            '''
          }
        }
      }
      post {
        always {
          cleanWs()
        }
      }
    }
  }

  post {
    success {
      echo "OK: ${env.GIT_COMMIT}"
    }
    failure {
      echo "Failed: ${env.BUILD_URL}"
    }
  }
}
