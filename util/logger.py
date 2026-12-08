import os
import datetime
import shutil
from termcolor import colored

class Logger:

    def __init__(
        self,
        folderName,
        rootName,
        flagFrint = True,
        flagSave = True
    ):
        self.flagFrint = flagFrint
        self.flagSave = flagSave

        self.folderName = folderName
        self.rootName = rootName

        if not os.path.exists(self.rootName):
            os.mkdir(self.rootName)

        self.logPath = os.path.join(self.rootName, self.folderName)
        print(colored("Saving iteration log into ", 'white') 
              + colored(self.logPath, 'blue')
              + colored("/loss.log", 'blue'))

        self.t0 = datetime.datetime.now().strftime("%I:%M%p on %B %d, %Y")
        print(self.t0)

        self.fileName = 'loss.log'
        self.filePath = os.path.join(self.logPath, self.fileName)

        if self.flagSave:
            if not os.path.exists(self.logPath):
                os.mkdir(self.logPath)

            # If an existing loss.log is non-zero in size, back it up and create a fresh one.
            if os.path.exists(self.filePath):
                size = os.path.getsize(self.filePath)
                if size > 0:
                    i = 1
                    while True:
                        # zero-pad to three digits:
                        backup_name = f"loss.log.{i:03d}"
                        backup_file = os.path.join(self.logPath, backup_name)
                        if not os.path.exists(backup_file):
                            shutil.move(self.filePath, backup_file)
                            break
                        i += 1
                    # Now create a brand‐new loss.log
                    self.file = open(self.filePath, 'w')
                    self.file.write('Logs start:\n')
                else:
                    # File exists but is empty —> just open in append mode
                    self.file = open(self.filePath, 'a+')
            else:
                # No existing file —> create a new one
                self.file = open(self.filePath, 'w')
                self.file.write('Logs start:\n')

    def print_and_save(self, string, *args):
        if not isinstance(string, str):
            string = str(string)

        if self.flagFrint:
            print(string % args)

        if self.flagSave:
            # Always open in append so we don't overwrite mid‐session
            with open(self.filePath, 'a+') as f:
                f.write(string % args)
                f.write('\n')

    def close(self):
        if hasattr(self, 'file'):
            self.file.close()
