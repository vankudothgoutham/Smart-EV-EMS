# Uploading to GitHub

1. Extract the ZIP file. Open the Smart-EV-EMS folder, not its parent.
2. Read the README and run the test and experiment commands. Check that you can
   explain the model and simulation personally.
3. Review the dataset provenance and get approval from your team/institution
   before publishing. Start with a private GitHub repository if unsure.
4. On GitHub, create a new repository called `Smart-EV-EMS`. Do not initialize
   it with an additional README if uploading via Git.
5. In VS Code terminal at the project root:

```bash
git init
git add .
git commit -m "Add reproducible EV charging energy management research prototype"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/Smart-EV-EMS.git
git push -u origin main
```

Replace YOUR_USERNAME with your real GitHub username. Authenticate with GitHub
when prompted. Alternatively use GitHub's Add file / Upload files interface
and upload the extracted repository contents (not the ZIP). GitHub Actions
should run the included unit tests after the push.

Suggested description: "Forecast-assisted EV charging station EMS with solar
PV, battery storage, tree-based prediction, and continuous-action PPO."

Suggested topics: energy-management, electric-vehicles, reinforcement-learning,
ppo, solar-energy, random-forest, xgboost, microgrid, python, research.

Use the URL `https://github.com/YOUR_USERNAME/Smart-EV-EMS` on your resume only
after you have created the repository and verified the link.
