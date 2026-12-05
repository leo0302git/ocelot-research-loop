"""Schedule a separate Pages export every ten minutes on the training Mac."""
import os
import plistlib
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parents[1]
folder = root/'.publish'
folder.mkdir(exist_ok=True)
label = 'ai.ocelot.team.pages'
source = os.environ.get('OCELOT_RUN_SOURCE', str(root))
job = {'Label':label,'ProgramArguments':['/bin/bash',str(root/'dashboard/publish.sh')],
       'WorkingDirectory':str(root),'StartInterval':600,'RunAtLoad':True,
       'EnvironmentVariables':{'PATH':os.environ['PATH'], 'OCELOT_RUN_SOURCE':source},
       'StandardOutPath':str(folder/'pages.log'),'StandardErrorPath':str(folder/'pages.err')}
path = folder/(label+'.plist')
path.write_bytes(plistlib.dumps(job))
subprocess.run(['launchctl','bootstrap',f'gui/{os.getuid()}',str(path)],check=True)
