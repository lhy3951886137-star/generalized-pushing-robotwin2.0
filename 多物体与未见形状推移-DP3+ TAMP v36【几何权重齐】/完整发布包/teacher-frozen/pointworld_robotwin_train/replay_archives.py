"""Restore allowlisted official replay HDF5 files with resumable transfers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile
import time
from urllib.request import Request, urlopen


PACKAGES = {
    'behavior-0001': ('PointWorld-BEHAVIOR','behavior/flows/task-0001',2),
    'droid-000000': ('PointWorld-DROID','droid/flows-fs-optimized/shard-000000',1),
    'droid-000001': ('PointWorld-DROID','droid/flows-fs-optimized/shard-000001',1),
    'droid-000002': ('PointWorld-DROID','droid/flows-fs-optimized/shard-000002',1),
}
HOSTS = ('hf-mirror.com','huggingface.co')


def metadata(repo,folder):
    for host in HOSTS:
        url = f'https://{host}/api/datasets/nvidia/{repo}/tree/main/{folder}'
        try:
            with urlopen(url,timeout=25) as response:
                return {entry['path']:entry for entry in json.load(response)}
        except (OSError, ValueError):
            continue
    raise RuntimeError(f'Cannot retrieve release metadata for {repo}/{folder}')


def checksum(path):
    sha = hashlib.sha256()
    with path.open('rb') as content:
        for chunk in iter(lambda:content.read(8*1024**2),b''):
            sha.update(chunk)
    return sha.hexdigest()


def fetch(repo,item,path):
    expected = item['lfs']['oid']
    size = int(item['size'])
    if path.is_file() and path.stat().st_size==size and checksum(path)==expected:
        return path
    chunks = path.with_name(path.name+'.ranges')
    chunks.mkdir(parents=True,exist_ok=True)
    slice_size = 64*1024**2

    def range_file(index):
        file = chunks/f'{index:04d}'
        lo,hi = index*slice_size,min(size,(index+1)*slice_size)-1
        for attempt in range(10):
            n = file.stat().st_size if file.exists() else 0
            if n==hi-lo+1:
                return file
            if n>hi-lo+1:
                raise RuntimeError(f'Oversized range: {file}')
            host = HOSTS[1 if attempt in {4,8} else 0]
            url = f'https://{host}/datasets/nvidia/{repo}/resolve/main/{item["path"]}?download=true'
            if attempt:
                url += f'&pw_range={lo+n}-{hi}-{attempt}'
            req = Request(url,headers={'Range':f'bytes={lo+n}-{hi}','Accept-Encoding':'identity'})
            try:
                with urlopen(req,timeout=60) as response:
                    match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',response.headers.get('Content-Range',''))
                    if response.status!=206 or not match or tuple(map(int,match.groups()))!=(lo+n,hi,size):
                        raise RuntimeError('Archive server did not honor the requested range')
                    remaining = hi-lo+1-n
                    with file.open('ab') as out:
                        while remaining:
                            block = response.read(min(remaining,1024*1024))
                            if not block:
                                raise OSError('Incomplete byte range')
                            out.write(block)
                            remaining -= len(block)
                    return file
            except (OSError,RuntimeError) as error:
                status = getattr(error,'code',None)
                headers = getattr(error,'headers',{})
                retry_after = headers.get('Retry-After','') if headers else ''
                delay = min(120,10*2**attempt) if status in {429,503} else 2+attempt
                if retry_after.isdigit():
                    delay = max(delay,int(retry_after))
                print('RETRY_RANGE',repo,index,attempt,type(error).__name__,status,delay,str(error)[:100],flush=True)
                time.sleep(delay)
        raise RuntimeError(f'Failed archive range {index}: {item["path"]}')

    count = (size+slice_size-1)//slice_size
    with ThreadPoolExecutor(max_workers=6) as pool:
        parts = list(pool.map(range_file,range(count)))
    temporary = path.with_name(path.name+'.pending')
    with temporary.open('wb') as out:
        for part in parts:
            with part.open('rb') as src:
                for block in iter(lambda:src.read(8*1024**2),b''):
                    out.write(block)
    if temporary.stat().st_size!=size or checksum(temporary)!=expected:
        chunks.rename(chunks.with_name(f'{chunks.name}.invalid-{time.time_ns()}'))
        raise RuntimeError(f'Archive SHA-256 mismatch: {item["path"]}')
    temporary.replace(path)
    print('VERIFIED_ARCHIVE',repo,path.name,size,expected,flush=True)
    return path


def unpack(parts,dest):
    # zstd treats the multipart release as one byte stream.
    with subprocess.Popen(['cat',*map(str,parts)],stdout=subprocess.PIPE) as source:
        with subprocess.Popen(['zstd','-dc'],stdin=source.stdout,stdout=subprocess.PIPE) as decoded:
            source.stdout.close()
            extracted = 0
            with tarfile.open(fileobj=decoded.stdout, mode='r|') as archive:
                for member in archive:
                    name = PurePosixPath(member.name)
                    if not member.isfile() or name.suffix not in {'.h5','.hdf5'}:
                        continue
                    if name.is_absolute() or '..' in name.parts:
                        raise ValueError(f'Unsafe package member {name}')
                    file = dest.joinpath(*name.parts)
                    file.parent.mkdir(parents=True,exist_ok=True)
                    temporary = file.with_suffix('.tmp')
                    with archive.extractfile(member) as src, temporary.open('wb') as out:
                        for block in iter(lambda:src.read(8*1024**2),b''):
                            out.write(block)
                    temporary.replace(file)
                    extracted+=1
            for _ in iter(lambda:decoded.stdout.read(1024*1024),b''):
                pass
            if decoded.wait() or source.wait() or extracted==0:
                raise RuntimeError('Official package unpacking failed')
    return extracted


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--package',choices=PACKAGES,required=True)
    args = p.parse_args()
    folder = args.root/args.package
    folder.mkdir(parents=True,exist_ok=True)
    status = folder/'verified.json'
    if status.exists():
        print(status.read_text(),flush=True)
        return
    repo,path,count = PACKAGES[args.package]
    release = metadata(repo,path)
    records,parts = [],[]
    for index in range(count):
        filename = f'package.tar.zst.part-{index:04d}'
        item = release[f'{path}/{filename}']
        parts.append(fetch(repo,item,folder/filename))
        records.append(dict(path=item['path'],sha256=item['lfs']['oid'],bytes=item['size']))
    total = unpack(parts,folder/'restored')
    temporary = status.with_suffix('.pending')
    temporary.write_text(json.dumps(dict(repo=repo,members=total,archives=records),indent=2))
    temporary.replace(status)
    print('REPLAY_PACKAGE_READY',args.package,total,flush=True)


if __name__=='__main__':
    main()
