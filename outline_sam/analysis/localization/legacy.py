"""Isolated, immutable generators for existing SAM evidence.

This is a fixed source dependency, not the current policy implementation. Its
actual archived bytes are compiled and hashed unchanged. New geometry lives in
scene.py, geometry.py and instances.py; their hashes are recorded separately.
"""
import builtins
import hashlib
import importlib
import importlib.abc
import importlib.util
import json
import linecache
import os
from pathlib import Path
import sys
import types
import zipfile
from .common import ROOT,configuration,digest,frozen_archive_path

_PREFIX='_solar_frozen'
_ARCHIVE=None
_MANIFEST=None
_PID=None
_REAL_IMPORT=builtins.__import__


def _archive():
    global _ARCHIVE,_MANIFEST,_PID
    if _ARCHIVE is None or _PID!=os.getpid():
        entry=configuration()['frozen_sources'];path=frozen_archive_path()
        if digest(path)!=entry['sha256']:raise RuntimeError('Frozen SAM source archive changed')
        _ARCHIVE=zipfile.ZipFile(path);_PID=os.getpid()
        _MANIFEST=json.loads(_ARCHIVE.read('manifest.json'))
    return _ARCHIVE


def source_bytes(name):
    archive=_archive();data=archive.read(name+'.py')
    if hashlib.sha256(data).hexdigest()!=_MANIFEST[name]:raise RuntimeError('Frozen source member changed: '+name)
    return data


def source_hash(name):
    return hashlib.sha256(source_bytes(name)).hexdigest()


def _source_sha(path):
    p=Path(path).absolute()
    _archive()
    if p.parent==ROOT/'analysis' and p.suffix=='.py' and p.stem in _MANIFEST:return source_hash(p.stem)
    return digest(path)


def _import(name,globals=None,locals=None,fromlist=(),level=0):
    _archive()
    if not level and name in _MANIFEST:
        return importlib.import_module(_PREFIX+'.'+name)
    return _REAL_IMPORT(name,globals,locals,fromlist,level)


class _Loader(importlib.abc.Loader):
    def __init__(self,name):self.name=name
    def create_module(self,spec):return None
    def exec_module(self,mod):
        data=source_bytes(self.name);filename=str(ROOT/'analysis'/(self.name+'.py'))
        mod.__file__=filename;mod.__package__=_PREFIX
        scope=dict(vars(builtins));scope['__import__']=_import;mod.__dict__['__builtins__']=scope
        linecache.cache[filename]=(len(data),None,data.decode('utf-8').splitlines(keepends=True),filename)
        exec(compile(data,filename,'exec'),mod.__dict__)
        if self.name=='sam2_auto':mod.sha=_source_sha
        # The archived peer encoder used the original machine's torch cache.
        # Redirect it before any consumer imports its WEIGHTS constant.
        if self.name=='localization_peer_appearance':
            mod.WEIGHTS=ROOT/configuration()['models']['peer_resnet18']['path']
        mod.__frozen_source_sha256__=hashlib.sha256(data).hexdigest()


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname.startswith(_PREFIX+'.'):
            name=fullname[len(_PREFIX)+1:]
            _archive()
            if name in _MANIFEST:return importlib.util.spec_from_loader(fullname,_Loader(name))
        return None


def module(name):
    _archive()
    if name not in _MANIFEST:raise ImportError('Unknown frozen source: '+name)
    if _PREFIX not in sys.modules:
        package=types.ModuleType(_PREFIX);package.__path__=[];package.__package__=_PREFIX;sys.modules[_PREFIX]=package
        sys.meta_path.insert(0,_Finder())
    return importlib.import_module(_PREFIX+'.'+name)
