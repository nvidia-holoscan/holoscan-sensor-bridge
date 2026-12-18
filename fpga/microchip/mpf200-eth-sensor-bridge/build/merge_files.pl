#=================================================================================================
#-- Copyright 2025-2026 Microchip Technology Inc. and its subsidiaries
#--
#-- Redistribution and use in source and binary forms, with or without
#-- modification, are permitted provided that the following conditions
#-- are met:
#-- 1. Redistributions of source code must retain the above copyright
#--    notice, this list of conditions and the following disclaimer.
#-- 2. Redistributions in binary form must reproduce the above copyright
#--    notice, this list of conditions and the following disclaimer in the
#--    documentation and/or other materials provided with the distribution.
#-- 3. Neither the name of Microchip Technology Inc. nor the names of its
#--    contributors may be used to endorse or promote products derived from
#--    this software without specific prior written permission.
#--
#-- THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS “AS IS”
#-- AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
#-- IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
#-- DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
#-- FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
#-- DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
#-- SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
#-- CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
#-- OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
#-- OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#=================================================================================================
use strict;
use warnings;
use File::Find;
use File::Spec;
use Cwd qw(abs_path);
use FindBin qw($RealBin);

# Hololink root: two levels up from this script (syn/bajoran_.../), then vrtl/hololink
my $start_dir = abs_path(File::Spec->catdir($RealBin, '..', '..', '..', 'nv_hsb_ip'));
die "Cannot find hololink RTL (expected under vrtl/hololink next to syn/):\n  tried: $start_dir\n"
  unless $start_dir && -d $start_dir;

# Output next to this script (not cwd)
my $output_file = File::Spec->catfile($RealBin, 'NV_HSB_IP_flat.sv');

# Arrays to store file paths (absolute, so merge works regardless of cwd)
my @pkg_files;
my @other_files;

# Subroutine to be called for each file found
sub wanted {
    return unless -f $File::Find::name;
    # Only Verilog / SystemVerilog sources (.sv before .v in alternation)
    return unless $File::Find::name =~ /\.(?:sv|v)$/i;
    # Exclude entire vcfiles/ tree (Makeppfile, spyglass tcl, etc.)
    return if $File::Find::name =~ m{[/\\]vcfiles(?:[/\\]|$)}i;
    # Exclude entire ref_design/ tree
    return if $File::Find::name =~ m{[/\\]ref_design(?:[/\\]|$)}i;

    my $full = abs_path($File::Find::name);
    return unless defined $full;

    print "$full\n";
    if ($full =~ /_pkg\.sv$/) {
        push @pkg_files, $full;
    }
    else {
        push @other_files, $full;
    }
}

# Traverse the directory tree starting from $start_dir (recursive)
find(\&wanted, $start_dir);

# Stable merge order across runs
@pkg_files   = sort @pkg_files;
@other_files = sort @other_files;

if (!@pkg_files && !@other_files) {
    die "No files found under $start_dir (check exclusions and permissions).\n";
}

# Open the output file for writing
open my $out_fh, '>', $output_file or die "Cannot open $output_file: $!";

# Subroutine to read and merge the contents of files
sub merge_files {
    my ($files_ref) = @_;
    foreach my $file (@$files_ref) {
        open my $in_fh, '<', $file or die "Cannot open $file: $!";
        while (my $line = <$in_fh>) {
            print $out_fh $line;
        }
        close $in_fh;
    }
}

# Merge the contents of _pkg.sv files first
merge_files(\@pkg_files);

# Merge the contents of the other files
merge_files(\@other_files);

# Close the output file
close $out_fh;

print "All files have been merged into $output_file\n";
