# contributing to edgechef

thank you for your interest in contributing to edgechef! this document provides guidelines and instructions for contributing.

## code of conduct

be respectful, inclusive, and professional. we're all here to build something great.

## getting started

1. read [instructions.md](instructions.md) completely
2. set up your development environment
3. familiarize yourself with the codebase
4. check open issues for tasks

## how to contribute

### reporting bugs

1. check if the bug is already reported
2. use the bug report template in `.github/ISSUE_TEMPLATE/bug.yml`
3. provide detailed reproduction steps
4. include system information and logs

### suggesting features

1. check if the feature is already requested
2. use the feature template in `.github/ISSUE_TEMPLATE/feature.yml`
3. explain the use case and motivation
4. provide implementation suggestions if possible

### submitting code

1. fork the repository
2. create a feature branch (`feat/my-feature`)
3. write code following our standards
4. add tests for new functionality
5. ensure all tests pass
6. submit a pull request

## code standards

### python style

- use ruff for linting and formatting
- follow pep 8 guidelines
- use type hints for all functions
- write docstrings for public apis

### commit messages

- lowercase only
- single line (no bullets)
- short but specific
- present tense

example: `add frame sampler with configurable fps`

### testing

- write unit tests for all new functions
- maintain minimum 80% code coverage
- use pytest fixtures for setup
- mock external dependencies

## pull request process

1. fill out the pr template completely
2. link related issues
3. ensure ci passes
4. request review from a team member
5. address feedback promptly
6. squash commits before merge

## questions?

open an issue or reach out to the team leads.

---

*thank you for contributing!*
