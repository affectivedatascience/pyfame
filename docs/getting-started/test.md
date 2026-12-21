# Testing

---

## Overview
Code reliability in PyFAME is enforced by an automated pytest suite run on every commit to the GitHub repository via GitHub Actions. Developers can also run these same tests locally.

---

## Running the test suite
Developers first need to have PyFAME's GitHub repository cloned locally:
```shell
git clone https://github.com/affectivedatascience/pyfame.git
```
Then ensure that all the required dependencies are installed by running the following:
```shell
pip install -r requirements.txt -r requirements_dev.txt
```
You will then want to open your terminal under the `tests/` subdirectory, where you can run the entire testing suite or a specific subfolder using:
```shell
pytest

# or

pytest ./analyse    # This can be any subfolder, or a specific test file path
```

---

## Developing new features
The test suite is designed to mirror the hierarchical organization of PyFAMEs source code, in order to make it as easy as possible to extend the package and test new features. Depending on which PyFAME module you are extending, you can simply run that module's test cases only during development, and you can freely modify that modules test cases without worrying about breaking the entire test suite. 