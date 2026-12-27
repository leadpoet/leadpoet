# Bake reads these from the runner environment. Both targets use the checked-out
# repository root and share one BuildKit builder, without publishing images.
variable "GITHUB_SHA" {}
variable "GITHUB_RUN_ID" {}
variable "GITHUB_REF_NAME" {}

target "gateway" {
  dockerfile = "gateway/Dockerfile"
  tags = ["leadpoet-gateway:${GITHUB_SHA}"]
  args = {
    BUILD_ID = GITHUB_RUN_ID
    GITHUB_SHA = GITHUB_SHA
    GITHUB_REF_NAME = GITHUB_REF_NAME
  }
}

target "arena-judge" {
  dockerfile = "lab_arena/judge/Dockerfile"
  tags = ["leadpoet-arena-judge:${GITHUB_SHA}"]
  args = {
    LEADPOET_BUILD_COMMIT = GITHUB_SHA
  }
}
